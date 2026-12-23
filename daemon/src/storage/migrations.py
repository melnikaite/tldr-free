"""Idempotent schema migrations.

A ``_migrations`` table tracks which migrations have been applied. Each
migration is a callable taking a sqlite3-style connection (``Connection``-
compatible — SQLAlchemy gives us ``raw_connection`` which exposes
``cursor()`` / ``execute()`` of the underlying DB-API).

Migration v1 creates:
- The Job and Message tables (matching the SQLModel classes in db.py).
- An FTS5 virtual table ``job_fts`` indexing title/raw_text/summary_md
  with the unicode61 tokenizer (remove_diacritics=2).
- Triggers (AI/AD/AU) that mirror Job rows into job_fts so FTS stays in sync.

Pragmas live in db.py (per-connection); we don't repeat them here, but the
runner verifies WAL mode is active after migrations as a sanity check.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from sqlalchemy.engine import Engine

log = logging.getLogger(__name__)


Migration = Callable[[Any], None]


_MIGRATIONS_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS _migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
)
"""


# ---------------------------------------------------------------------------
# v1 — initial schema
# ---------------------------------------------------------------------------


_V1_STATEMENTS: tuple[str, ...] = (
    # Core tables. We create them via raw SQL (rather than
    # SQLModel.metadata.create_all) because we need the FTS table and triggers
    # to live alongside, and we want one consistent migration story.
    """
    CREATE TABLE IF NOT EXISTS job (
        id TEXT PRIMARY KEY,
        url TEXT NOT NULL,
        kind TEXT NOT NULL,
        status TEXT NOT NULL,
        title TEXT,
        duration_seconds INTEGER,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        completed_at TEXT,
        error TEXT,
        progress_stage TEXT,
        raw_text TEXT,
        summary_md TEXT,
        transcript_source TEXT,
        video_id TEXT,
        audio_path TEXT,
        audio_duration_seconds REAL
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_job_url ON job (url)",
    "CREATE INDEX IF NOT EXISTS ix_job_status ON job (status)",
    "CREATE INDEX IF NOT EXISTS ix_job_created_at ON job (created_at)",
    """
    CREATE TABLE IF NOT EXISTS message (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (job_id) REFERENCES job(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_message_job_id ON message (job_id)",
    "CREATE INDEX IF NOT EXISTS ix_message_created_at ON message (created_at)",
    # FTS5 virtual table over Job rows. content='job' / content_rowid='rowid'
    # makes this an "external content" table — the actual text lives in the
    # base table, FTS only stores the index. Triggers below mirror writes.
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS job_fts USING fts5(
        title,
        raw_text,
        summary_md,
        content='job',
        content_rowid='rowid',
        tokenize='unicode61 remove_diacritics 2'
    )
    """,
    # AI: after an INSERT into job, write the same row into job_fts.
    """
    CREATE TRIGGER IF NOT EXISTS job_ai
    AFTER INSERT ON job
    BEGIN
        INSERT INTO job_fts(rowid, title, raw_text, summary_md)
        VALUES (new.rowid, new.title, new.raw_text, new.summary_md);
    END
    """,
    # AD: before a DELETE on job, send a "delete" command to FTS for that rowid.
    # The FTS5 special-syntax "delete" needs the old values to keep its index
    # consistent.
    """
    CREATE TRIGGER IF NOT EXISTS job_ad
    AFTER DELETE ON job
    BEGIN
        INSERT INTO job_fts(job_fts, rowid, title, raw_text, summary_md)
        VALUES ('delete', old.rowid, old.title, old.raw_text, old.summary_md);
    END
    """,
    # AU: on UPDATE, both delete the old FTS row and insert the new one.
    """
    CREATE TRIGGER IF NOT EXISTS job_au
    AFTER UPDATE ON job
    BEGIN
        INSERT INTO job_fts(job_fts, rowid, title, raw_text, summary_md)
        VALUES ('delete', old.rowid, old.title, old.raw_text, old.summary_md);
        INSERT INTO job_fts(rowid, title, raw_text, summary_md)
        VALUES (new.rowid, new.title, new.raw_text, new.summary_md);
    END
    """,
)


def _migration_v1(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V1_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v2 — drop unused FTS5 infrastructure
# ---------------------------------------------------------------------------
# job_fts and its sync triggers were added "for future search" but no search
# endpoint was ever implemented. Drop them to remove dead maintenance overhead.

_V2_STATEMENTS: tuple[str, ...] = (
    "DROP TRIGGER IF EXISTS job_ai",
    "DROP TRIGGER IF EXISTS job_ad",
    "DROP TRIGGER IF EXISTS job_au",
    "DROP TABLE IF EXISTS job_fts",
)


def _migration_v2(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V2_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v3 — transcript_language + transcript_translation table
# ---------------------------------------------------------------------------
# Adds the source-language column on Job (populated by Whisper's auto-detect
# via the patched mlx-server response, or by the YouTube caption track's
# language for the fast path), and a separate ``transcript_translation``
# table to cache user-requested translations of a job's transcript.
#
# Legacy rows have no language captured (this column didn't exist yet). We
# backfill them as ``'en'`` per the agreed policy — most existing local
# transcripts are English by accident of the dev environment, and an
# explicit code is better than ``None`` (the UI would otherwise show
# "Original" with no chip-clickable language).

_V3_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE job ADD COLUMN transcript_language TEXT",
    "UPDATE job SET transcript_language = 'en' WHERE transcript_language IS NULL",
    # Translation cache. PK is (job_id, language_code) so a re-POST for the
    # same language idempotently updates the same row instead of inserting.
    # ``status`` flows: queued → running → done | failed. ``text`` is only
    # populated on ``done``; ``error`` only on ``failed``.
    """
    CREATE TABLE IF NOT EXISTS transcript_translation (
        job_id TEXT NOT NULL,
        language_code TEXT NOT NULL,
        status TEXT NOT NULL,
        text TEXT,
        error TEXT,
        progress_percent INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (job_id, language_code),
        FOREIGN KEY (job_id) REFERENCES job(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_transcript_translation_status "
    "ON transcript_translation (status)",
)


def _migration_v3(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V3_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v4 — fine-grained transcript segments
# ---------------------------------------------------------------------------
# Adds Job.raw_segments_json so the Transcript-tab UI can render one line
# per actual Whisper segment (typically 1-5 s) instead of the 30 s buckets
# raw_text uses for summary / Q&A. Legacy jobs and PAGE / PDF jobs leave
# this null — the Transcript tab falls back to raw_text in that case.

_V4_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE job ADD COLUMN raw_segments_json TEXT",
)


def _migration_v4(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V4_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v5 — alt_media_candidates_json
# ---------------------------------------------------------------------------
# Round-trip storage for the "other playable sources we saw on the page"
# list that the extension's media scanner produces. The sidepanel uses
# this to render a "wrong source?" picker chip when a page has more than
# one candidate (lecture page with 3 talks, news article with embedded
# video + promo, …). Daemon never reads it itself — pure UI state.

_V5_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE job ADD COLUMN alt_media_candidates_json TEXT",
)


def _migration_v5(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V5_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v6 — Message.frame_refs_json
# ---------------------------------------------------------------------------
# The video frame(s) that actually backed a visual claim in a QA answer (see
# api.schemas.FrameRef / llm/qa.py's LOOK step), JSON-encoded, one entry per
# relevant moment. Null for user messages and for assistant messages whose
# LOOK step never ran or found nothing relevant. Read by the sidepanel so
# reopening a job's chat renders the same thumbnail without redoing the
# LOOK step.

_V6_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE message ADD COLUMN frame_refs_json TEXT",
)


def _migration_v6(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V6_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v7 — Job.added_at (machine-local "when did this row appear here")
# ---------------------------------------------------------------------------
# ``created_at`` means "when the material was processed" and keeps that
# meaning — it's what the Library shows and sorts by. But importing a bundle
# (see storage/bundle.py) preserves the EXPORTING machine's created_at, and
# the retention sweep deletes by age — so a freshly imported archive of old
# material could get swept on its very next pass. ``added_at`` answers a
# different question ("when did this row land on THIS machine") and is what
# retention now sweeps on instead (see repo.delete_jobs_older_than).
#
# Backfill is the point of the whole design: every pre-existing row gets
# ``added_at = created_at`` (the row already existed on this machine as of
# its created_at — nothing was imported before this column existed), so
# after this migration no query anywhere needs a COALESCE or an "if
# imported" branch, and an existing database behaves exactly as it did
# before. New rows set both explicitly (repo.create_job: added_at =
# created_at = now; repo.insert_imported_job: created_at from the bundle,
# added_at = now).

_V7_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE job ADD COLUMN added_at TEXT",
    "UPDATE job SET added_at = created_at WHERE added_at IS NULL",
    "CREATE INDEX IF NOT EXISTS ix_job_added_at ON job (added_at)",
)


def _migration_v7(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V7_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v8 — Job.transcript_missing_seconds
# ---------------------------------------------------------------------------
# Whisper occasionally decode-loops near the end of a chunk/file and never
# recovers real speech afterwards; workers/transcribe.py's coverage check
# now retries that tail a bounded number of times, and this column is where
# it reports a shortfall that survived retries — a job that otherwise looks
# perfectly normal (status="done", no error) but whose transcript is known
# to stop short of the material's actual length. See
# transcribe.TranscribeResult.missing_seconds / transcribe._ensure_coverage.
#
# Null for every pre-existing row (no way to retroactively know) and for
# every non-Whisper transcript source (PAGE/PDF/YouTube-caption jobs never
# write this column at all) — both read the same as "nothing to report".

_V8_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE job ADD COLUMN transcript_missing_seconds REAL",
)


def _migration_v8(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V8_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v9 — Job.queued_reason
# ---------------------------------------------------------------------------
# workers/pipeline.py writes this when a YouTube job's transcript fast path
# (youtube-transcript-api, then yt-dlp captions) is exhausted and the job is
# about to be handed to the deferred Whisper queue — one of
# api.schemas.DeferredReason's three string values (transcript_unavailable /
# transcript_blocked / network_error). Previously that reason only ever
# reached a live SSE ``stage`` event; a side panel that opened after the job
# had already settled into ``queued`` had no way to recover it. This column
# is what lets a cold ``GET /jobs/{id}`` show the same explanation.
#
# Null for every pre-existing row and for every job that never parked this
# way (media jobs dropped straight onto Whisper via ``_run_media`` never had
# a reason to begin with). Cleared back to ``None`` by ``runner.py``'s
# ``_process_one`` the moment the job actually resumes (dequeues and starts
# downloading) — see repo.update_status's ``queued_reason`` sentinel — so it
# never lingers on a job that later completes normally.

_V9_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE job ADD COLUMN queued_reason TEXT",
)


def _migration_v9(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V9_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v10 — Job.diagnostics_json
# ---------------------------------------------------------------------------
# A non-sensitive, persisted diagnostic record of a Whisper job's
# transcription attempt: the chunking decision and why, every coverage-
# recheck window with its verdict, the Whisper backend/model in use, the
# yt-dlp version, and the final transcript_missing_seconds — see
# workers/transcribe.py's TranscribeDiagnostics (built up during
# transcribe_audio()) and workers/runner.py (JSON-serialises it here via
# repo.set_extracted / repo.mark_done). Surfaced to a human via
# GET /jobs/{id}/diagnostics (api/jobs.py) — the whole point of this column
# is to make a bad Whisper result diagnosable by someone who isn't sitting
# at the machine reading rotating logs by hand, and to survive that
# rotation in the first place.
#
# Whisper-only by construction (PAGE/PDF/YouTube-caption-fast-path jobs
# never call transcribe_audio, so they never pass this) and null for every
# pre-existing row (no way to retroactively reconstruct it) — both read the
# same as "nothing to show", exactly like transcript_missing_seconds
# before it.
#
# Deliberately excludes cookies (transcribe.py never receives them to begin
# with) and full transcript text (coverage-recheck entries carry only
# timestamps/counts/a verdict string, never what a recheck actually
# transcribed) — see TranscribeDiagnostics's own docstring for the full
# audit of what this column can and cannot contain. That's what makes it
# safe to include verbatim in the export bundle (storage/bundle.py) and
# hand to someone else.

_V10_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE job ADD COLUMN diagnostics_json TEXT",
)


def _migration_v10(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V10_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v11 — Job.moment_findings_json
# ---------------------------------------------------------------------------
# A persisted record of the summary-time frame-analysis step's visual
# findings: for a job with a timestamped speech transcript
# (workers.deixis.candidates_for_job), workers/pipeline.py walks a handful of
# moments where the speech points at the video's picture, asks a multimodal
# LLM what's actually shown (llm/vision.py's analyze_summary_frames, via the
# summary-anchored prompts/summary_frames.txt — a sibling of the QA-anchored
# prompts/qa_frames.txt), and keeps only the moments the model judged to add
# something the transcript alone doesn't (relevant=true). This column is
# where those survivors are written so (a) the client can render thumbnails
# for them later without redoing any vision work, and (b) re-opening a job
# doesn't re-run the (slow) analysis.
#
# Shape: JSON list of {"seconds": float, "timecode": str, "phrase": str,
# "category": "action"|"object", "finding": str, "frame_url": str|None} —
# the same seconds/timecode/phrase/frame_url shape api.schemas.FrameRef
# already uses (see that class's docstring) plus category/finding, so one
# client-side renderer can serve both this and the QA LOOK-step thumbnails.
# EXTERNAL candidates never reach this step (no frame to fetch for them —
# see workers.deixis.DeixisCategory) and a moment judged NOT relevant is
# dropped entirely, not stored with an empty finding — only genuinely
# additive visual context is worth persisting.
#
# Only ever populated for jobs that qualify for deixis candidates in the
# first place (a timestamped, speech-derived transcript — PAGE/PDF jobs
# never touch this) and null for every pre-existing row (no way to
# retroactively analyse a video already summarised) — both read as "nothing
# to show", the same convention diagnostics_json (v10) and
# transcript_missing_seconds established before it.

_V11_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE job ADD COLUMN moment_findings_json TEXT",
)


def _migration_v11(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V11_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v12 — Job.media_url
# ---------------------------------------------------------------------------
# For a ``kind=media`` job the actual playable video lives at a URL the
# extension discovered ON the page (``JobCreateRequest.media_url``) —
# separate from ``Job.url``, which stays the human-visible PAGE the
# material was found on (library dedup, display, "open source" link).
# Summary-time frame analysis (workers/pipeline.py's _run_frame_analysis ->
# llm/vision.py's fetch_moment_frames -> workers/frames.fetch_frames) and
# the on-demand "look" affordance (api/jobs.py's POST /jobs/{id}/frames)
# both need a video URL to point yt-dlp at, and before this column existed
# both silently reached for ``job.url`` instead for a media job — sending
# yt-dlp at a page with no video on it, which cannot work regardless of
# cookies.
#
# This column persists that discovery so those two call sites can resolve
# the right URL long after the request that carried it is gone. Both are
# now expected to go through ``workers.frames.resolve_frame_source_url``,
# the one place that decides which of ``url``/``media_url`` a job's frame
# fetch should use, rather than re-deriving the rule at each call site.
#
# This does NOT reverse "media jobs are ephemeral on restart" (see
# .claude/workers.md): an in-flight media job still cannot be resumed after
# a daemon restart — ``workers/queue.py``'s ``re_enqueue_pending`` still
# marks it failed unconditionally, untouched by this column. This column
# only ever helps an ALREADY-FINISHED job's later frame analysis / on-demand
# frame fetch, which needs the same URL again well after the job reached
# "done" — a different problem from resuming an interrupted download.
#
# Null for every pre-existing row (no way to retroactively recover a
# per-request URL that was never stored) and for every non-media job
# (``repo.create_job`` only ever receives one from ``api/jobs.py``'s
# create_job route when the extension found a media candidate, which is
# precisely when ``kind`` becomes MEDIA) — both read as "nothing to use",
# the same convention every optional column since v7 has followed. A media
# job with a null ``media_url`` must make frame analysis degrade to doing
# nothing, never fall back to ``job.url`` (see
# ``resolve_frame_source_url``'s docstring for why that fallback would just
# silently resurrect the original bug).
#
# Deliberately excluded from the export bundle (storage/bundle.py): a
# media_url is frequently a signed/expiring CDN URL — closer to a
# credential than a public address — and this project already declines to
# persist cookies for exactly that reason. An imported job's media_url is
# always None regardless of what the exporting machine had (see
# bundle._write_job_entry / repo.insert_imported_job).

_V12_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE job ADD COLUMN media_url TEXT",
)


def _migration_v12(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V12_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v13 — network-sniffed streams (players in cross-origin iframes).
#
# ``media_headers_json``: the allow-listed Referer/Origin/User-Agent the
# player sent (``JobCreateRequest.media_headers``). Pirate-ish CDNs refuse
# requests without them, so the later frame fetch (workers/frames.py) needs
# them as much as the original download did. Unlike cookies these aren't
# credentials, so they are persisted — but, like ``media_url``, kept out of
# the export bundle.
#
# ``media_frame_url``: the stream ``workers/stream_resolve.py`` resolved to
# (the master playlist, which carries video) — preferred over ``media_url``
# by ``frames.resolve_frame_source_url``. The audio download itself may use
# an audio-only rendition playlist, which has no pixels to sample.
#
# ``media_selection_json``: the chosen audio/subtitle rendition names and
# languages (``api.schemas.MediaSelection``), shown via JobDetails.
#
# All NULL for pre-existing rows and for jobs without sniffed streams.
# ---------------------------------------------------------------------------

_V13_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE job ADD COLUMN media_headers_json TEXT",
    "ALTER TABLE job ADD COLUMN media_frame_url TEXT",
    "ALTER TABLE job ADD COLUMN media_selection_json TEXT",
)


def _migration_v13(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V13_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v14 — side-panel view state (where the reader left each item).
#
# ``job_view_state``: one row per job — last active tab (summary|transcript),
# a scroll anchor per tab (JSON, see ``api.schemas.ScrollAnchor``) and the
# last playback position of the job's media in seconds. Written by the side
# panel only; never touches ``job.updated_at`` (the Library sorts by it) and
# publishes no events.
#
# ``page_view_state``: per normalized page URL, the job last shown for it
# (the page job itself or one of its video chips' jobs), so reopening a page
# lands on the video the reader was watching.
#
# Both cascade-delete with the job they reference (repo.delete_job also
# deletes them explicitly, matching how Message rows are handled).
# ---------------------------------------------------------------------------

_V14_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS job_view_state (
        job_id TEXT PRIMARY KEY,
        active_tab TEXT,
        summary_scroll_json TEXT,
        transcript_scroll_json TEXT,
        playback_seconds REAL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (job_id) REFERENCES job(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS page_view_state (
        page_url TEXT PRIMARY KEY,
        job_id TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (job_id) REFERENCES job(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_page_view_state_job_id ON page_view_state (job_id)",
)


def _migration_v14(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        for stmt in _V14_STATEMENTS:
            cursor.execute(stmt)
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# v15 — user-given speaker names (diarization). JSON {"0": "Alice"} keyed
# by the ``speaker`` ids stored in raw_segments_json.
# ---------------------------------------------------------------------------


def _migration_v15(conn: Any) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        cursor.execute("PRAGMA table_info(job)")
        cols = {row[1] for row in cursor.fetchall()}
        if "speaker_names_json" not in cols:
            cursor.execute("ALTER TABLE job ADD COLUMN speaker_names_json TEXT")
    finally:
        cursor.close()


# ---------------------------------------------------------------------------
# Registry + runner
# ---------------------------------------------------------------------------


MIGRATIONS: list[tuple[int, Migration]] = [
    (1, _migration_v1),
    (2, _migration_v2),
    (3, _migration_v3),
    (4, _migration_v4),
    (5, _migration_v5),
    (6, _migration_v6),
    (7, _migration_v7),
    (8, _migration_v8),
    (9, _migration_v9),
    (10, _migration_v10),
    (11, _migration_v11),
    (12, _migration_v12),
    (13, _migration_v13),
    (14, _migration_v14),
    (15, _migration_v15),
]


def _applied_versions(conn: Any) -> set[int]:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        cursor.execute(_MIGRATIONS_TABLE_DDL)
        cursor.execute("SELECT version FROM _migrations")
        return {row[0] for row in cursor.fetchall()}
    finally:
        cursor.close()


def _record_applied(conn: Any, version: int) -> None:  # noqa: ANN401
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT OR IGNORE INTO _migrations (version, applied_at) "
            "VALUES (?, datetime('now'))",
            (version,),
        )
    finally:
        cursor.close()


def run_migrations(engine: Engine) -> list[int]:
    """Apply every registered migration that has not yet been recorded.

    Returns the list of versions that were freshly applied during this call
    (empty if the DB is already up to date).

    Idempotent: running twice on the same engine is a no-op for the second call.
    """
    raw = engine.raw_connection()
    try:
        applied = _applied_versions(raw)
        newly_applied: list[int] = []
        for version, migration in sorted(MIGRATIONS, key=lambda m: m[0]):
            if version in applied:
                continue
            log.info("storage: applying migration v%d", version)
            migration(raw)
            _record_applied(raw, version)
            newly_applied.append(version)
        raw.commit()
        if newly_applied:
            log.info("storage: applied migrations %s", newly_applied)
        else:
            log.debug("storage: no new migrations to apply")
        return newly_applied
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()


__all__ = ["MIGRATIONS", "run_migrations"]
