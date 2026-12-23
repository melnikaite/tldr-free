"""Migration runner tests — verifies schema migrations land and are idempotent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.storage import repo
from src.storage.db import dispose_engine, init_engine
from src.storage.migrations import (
    _MIGRATIONS_TABLE_DDL,
    MIGRATIONS,
    _record_applied,
    run_migrations,
)


@pytest.fixture
def fresh_engine(tmp_path: Path):
    """Build an isolated SQLite engine in a temp file. Disposes on teardown."""
    db_path = tmp_path / "test.db"
    engine = init_engine(db_path)
    try:
        yield engine
    finally:
        dispose_engine()


def _table_names(engine) -> set[str]:
    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")
        return {row[0] for row in cur.fetchall()}
    finally:
        raw.close()


def _trigger_names(engine) -> set[str]:
    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='trigger'")
        return {row[0] for row in cur.fetchall()}
    finally:
        raw.close()


def test_migrations_create_core_tables(fresh_engine) -> None:
    """All migrations applied on a fresh DB produce the expected schema."""
    applied = run_migrations(fresh_engine)
    assert applied == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

    tables = _table_names(fresh_engine)
    for required in ("job", "message", "transcript_translation", "_migrations"):
        assert required in tables, f"missing table {required!r}; got {tables}"

    # v2 dropped FTS5 infrastructure
    assert "job_fts" not in tables
    triggers = _trigger_names(fresh_engine)
    assert not {"job_ai", "job_ad", "job_au"} & triggers

    # v3 added the language column; v4 added raw_segments_json;
    # v5 added alt_media_candidates_json
    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        job_cols = {row[1] for row in cur.fetchall()}
        cur.execute("PRAGMA table_info(message)")
        message_cols = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "transcript_language" in job_cols
    assert "raw_segments_json" in job_cols
    assert "alt_media_candidates_json" in job_cols
    # v6 added message.frame_refs_json
    assert "frame_refs_json" in message_cols
    # v7 added job.added_at
    assert "added_at" in job_cols
    # v8 added job.transcript_missing_seconds
    assert "transcript_missing_seconds" in job_cols
    # v9 added job.queued_reason
    assert "queued_reason" in job_cols
    # v10 added job.diagnostics_json
    assert "diagnostics_json" in job_cols
    # v11 added job.moment_findings_json
    assert "moment_findings_json" in job_cols
    # v12 added job.media_url
    assert "media_url" in job_cols


def test_migration_runner_is_idempotent(fresh_engine) -> None:
    first = run_migrations(fresh_engine)
    second = run_migrations(fresh_engine)
    assert first == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    assert second == []  # nothing new to apply

    tables = _table_names(fresh_engine)
    assert "job" in tables
    assert "transcript_translation" in tables
    assert "job_fts" not in tables


# ---------------------------------------------------------------------------
# v6 regression — a DB that already ran v1-v5 (i.e. every real pre-existing
# install) must pick up ONLY v6 on the next start, and the resulting schema
# must actually support the frame_refs write path end to end. A test that
# only ever sees a freshly-created schema (run_migrations once, from empty)
# can't catch a bug where a new column was added to a FROZEN v1 instead of
# its own ALTER-TABLE version — v1 never re-runs on a DB that already
# recorded it, so the column would simply never appear. This is exactly the
# class of bug that slipped through before this test existed: `message` got
# `frame_refs_json` added straight into `_V1_STATEMENTS` instead of a new
# migration, which worked on every fresh test DB (v1 always runs there) and
# broke on every pre-existing one (v1 never runs there again).
# ---------------------------------------------------------------------------


def test_v6_applies_alone_on_a_db_already_at_v5(fresh_engine) -> None:
    """Simulates every real pre-existing daemon install: stop the runner at
    v5 (as if this code predated v6), then upgrade — v6 and every migration
    added since (v7, v8, v9, v10, v11, v12 — there's nothing between them to stop at)
    should apply, and frame_refs_json must land without touching anything
    else."""
    v1_through_v5 = [m for m in MIGRATIONS if m[0] <= 5]
    assert [v for v, _ in v1_through_v5] == [1, 2, 3, 4, 5]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(_MIGRATIONS_TABLE_DDL)
        cur.close()
        for version, migration in v1_through_v5:
            migration(raw)
            _record_applied(raw, version)
        raw.commit()
    finally:
        raw.close()

    # Sanity check: message has no frame_refs_json yet, matching the owner's
    # real (pre-v6) database exactly.
    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(message)")
        cols_before = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "frame_refs_json" not in cols_before

    # The upgrade: v6 through v12 are all new from this v5 baseline.
    applied = run_migrations(fresh_engine)
    assert applied == [6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(message)")
        cols_after = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "frame_refs_json" in cols_after

    # End-to-end: the actual write path this bug broke (a real daemon dies
    # here with "table message has no column named frame_refs_json" before
    # this fix) must work against the freshly-upgraded schema.
    job = repo.create_job(url="https://x", kind="page")
    frame_refs = [
        {
            "seconds": 12.0,
            "timecode": "00:12",
            "phrase": "this cream",
            "frame_url": f"/jobs/{job.id}/frames/t12/frame_02.jpg",
        }
    ]
    msg = repo.add_message(
        job.id, role="assistant", content="It's ACME cream.", frame_refs=frame_refs
    )
    assert msg.frame_refs_json is not None

    [stored] = repo.list_messages(job.id)
    assert stored.id == msg.id
    assert json.loads(stored.frame_refs_json) == frame_refs


# ---------------------------------------------------------------------------
# v7 regression — same class of bug the v6 test above guards against: a DB
# that already ran v1-v6 (every real pre-existing install as of the
# added_at feature) must pick up ONLY v7 on the next start, AND the backfill
# (added_at = created_at) must land per-row using EACH row's own created_at,
# not one shared value — a naive backfill using a single "now" timestamp
# for every row would silently make every pre-existing job look like it was
# just imported, defeating the entire point of the column.
# ---------------------------------------------------------------------------


def test_v7_backfills_added_at_to_each_rows_own_created_at_on_a_v6_db(
    fresh_engine,
) -> None:
    """Simulates every real pre-existing daemon install: stop the runner at
    v6 (as if this code predated v7), insert several rows with DIFFERENT
    created_at values using only the v1-v6 schema (no added_at column exists
    yet), then upgrade — v7 and every migration added since (v8, v9, v10, v11, v12)
    should apply, and every row's added_at must equal ITS OWN created_at,
    not a single backfill-time value."""
    v1_through_v6 = [m for m in MIGRATIONS if m[0] <= 6]
    assert [v for v, _ in v1_through_v6] == [1, 2, 3, 4, 5, 6]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(_MIGRATIONS_TABLE_DDL)
        cur.close()
        for version, migration in v1_through_v6:
            migration(raw)
            _record_applied(raw, version)
        raw.commit()

        # Insert rows with distinct created_at values directly — the v1-v6
        # schema has no added_at column, so this must go through raw SQL
        # rather than the Job ORM model (which already declares added_at).
        cur = raw.cursor()
        rows = [
            ("job-old", "https://old.example", "2010-03-14T00:00:00"),
            ("job-mid", "https://mid.example", "2018-07-04T12:00:00"),
            ("job-new", "https://new.example", "2023-11-30T23:59:59"),
        ]
        for job_id, url, created_at in rows:
            cur.execute(
                "INSERT INTO job (id, url, kind, status, created_at, updated_at) "
                "VALUES (?, ?, 'page', 'done', ?, ?)",
                (job_id, url, created_at, created_at),
            )
        raw.commit()
        cur.close()
    finally:
        raw.close()

    # Sanity check: no added_at column yet, matching a real pre-v7 database.
    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_before = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "added_at" not in cols_before

    applied = run_migrations(fresh_engine)
    assert applied == [7, 8, 9, 10, 11, 12, 13, 14, 15]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_after = {row[1] for row in cur.fetchall()}
        cur.execute("SELECT id, created_at, added_at FROM job ORDER BY id")
        by_id = {row[0]: (row[1], row[2]) for row in cur.fetchall()}
    finally:
        raw.close()

    assert "added_at" in cols_after
    for job_id, _url, created_at in rows:
        stored_created_at, stored_added_at = by_id[job_id]
        assert stored_created_at == created_at
        # Backfilled to ITS OWN created_at, not a single shared timestamp.
        assert stored_added_at == created_at


# ---------------------------------------------------------------------------
# v8 regression — same class of bug the v6/v7 tests above guard against: a
# DB that already ran v1-v7 (every real pre-existing install as of the
# transcript-coverage feature) must pick up ONLY v8 on the next start, and
# the actual write path (repo.set_extracted / repo.mark_done persisting a
# coverage shortfall) must work against the freshly-upgraded schema.
# ---------------------------------------------------------------------------


def test_v8_applies_alone_on_a_db_already_at_v7(fresh_engine) -> None:
    """Simulates every real pre-existing daemon install: stop the runner at
    v7, then upgrade — v8 and every migration added since (v9, v10, v11, v12) should
    apply, and transcript_missing_seconds must land without touching
    anything else."""
    v1_through_v7 = [m for m in MIGRATIONS if m[0] <= 7]
    assert [v for v, _ in v1_through_v7] == [1, 2, 3, 4, 5, 6, 7]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(_MIGRATIONS_TABLE_DDL)
        cur.close()
        for version, migration in v1_through_v7:
            migration(raw)
            _record_applied(raw, version)
        raw.commit()
    finally:
        raw.close()

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_before = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "transcript_missing_seconds" not in cols_before

    applied = run_migrations(fresh_engine)
    assert applied == [8, 9, 10, 11, 12, 13, 14, 15]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_after = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "transcript_missing_seconds" in cols_after

    # End-to-end: a Whisper job flagged incomplete, and a later successful
    # retry clearing that flag — both write paths that broke before v8.
    job = repo.create_job(url="https://x", kind="youtube")
    repo.set_extracted(
        job.id,
        raw_text="partial transcript",
        transcript_source="whisper",
        transcript_missing_seconds=360.0,
    )
    reloaded = repo.get_job(job.id)
    assert reloaded is not None
    assert reloaded.transcript_missing_seconds == 360.0

    repo.mark_done(
        job.id,
        raw_text="full transcript",
        summary_md="summary",
        transcript_source="whisper",
        transcript_missing_seconds=None,
    )
    reloaded = repo.get_job(job.id)
    assert reloaded is not None
    assert reloaded.transcript_missing_seconds is None


# ---------------------------------------------------------------------------
# v9 regression — same class of bug the v6/v7/v8 tests above guard against: a
# DB that already ran v1-v8 (every real pre-existing install as of the
# transcript-coverage feature) must pick up v9 (and everything added since)
# on the next start, and the actual write path (repo.update_status
# persisting/clearing a queued reason) must work against the freshly-
# upgraded schema.
# ---------------------------------------------------------------------------


def test_v9_applies_alone_on_a_db_already_at_v8(fresh_engine) -> None:
    """Simulates every real pre-existing daemon install: stop the runner at
    v8, then upgrade — v9 and every migration added since (v10, v11, v12) should
    apply, and queued_reason must land without touching anything else."""
    v1_through_v8 = [m for m in MIGRATIONS if m[0] <= 8]
    assert [v for v, _ in v1_through_v8] == [1, 2, 3, 4, 5, 6, 7, 8]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(_MIGRATIONS_TABLE_DDL)
        cur.close()
        for version, migration in v1_through_v8:
            migration(raw)
            _record_applied(raw, version)
        raw.commit()
    finally:
        raw.close()

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_before = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "queued_reason" not in cols_before

    applied = run_migrations(fresh_engine)
    assert applied == [9, 10, 11, 12, 13, 14, 15]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_after = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "queued_reason" in cols_after

    # End-to-end: a job parked with a reason, and the later resume-clear —
    # both write paths that broke before v9.
    job = repo.create_job(url="https://x", kind="youtube")
    repo.update_status(
        job.id,
        status="queued",
        progress_stage="queued",
        queued_reason="transcript_unavailable",
    )
    reloaded = repo.get_job(job.id)
    assert reloaded is not None
    assert reloaded.queued_reason == "transcript_unavailable"

    repo.update_status(
        job.id,
        status="running",
        progress_stage="downloading",
        queued_reason=None,
    )
    reloaded = repo.get_job(job.id)
    assert reloaded is not None
    assert reloaded.queued_reason is None


# ---------------------------------------------------------------------------
# v10 regression — same class of bug the v6/v7/v8/v9 tests above guard
# against: a DB that already ran v1-v9 (every real pre-existing install as
# of the job-diagnostics feature) must pick up ONLY v10 on the next start,
# and the actual write path (repo.set_extracted / repo.mark_done persisting
# a diagnostics record) must work against the freshly-upgraded schema.
# ---------------------------------------------------------------------------


def test_v10_applies_alone_on_a_db_already_at_v9(fresh_engine) -> None:
    """Simulates every real pre-existing daemon install: stop the runner at
    v9, then upgrade — v10 and every migration added since (v11, v12) should
    apply, and diagnostics_json must land without touching anything else."""
    v1_through_v9 = [m for m in MIGRATIONS if m[0] <= 9]
    assert [v for v, _ in v1_through_v9] == [1, 2, 3, 4, 5, 6, 7, 8, 9]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(_MIGRATIONS_TABLE_DDL)
        cur.close()
        for version, migration in v1_through_v9:
            migration(raw)
            _record_applied(raw, version)
        raw.commit()
    finally:
        raw.close()

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_before = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "diagnostics_json" not in cols_before

    applied = run_migrations(fresh_engine)
    assert applied == [10, 11, 12, 13, 14, 15]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_after = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "diagnostics_json" in cols_after

    # End-to-end: a Whisper job's diagnostic record persisted mid-pipeline,
    # then finalised at mark_done — both write paths that broke before v10.
    job = repo.create_job(url="https://x", kind="youtube")
    repo.set_extracted(
        job.id,
        raw_text="partial transcript",
        transcript_source="whisper",
        diagnostics_json=json.dumps({"chunking": {"chunked": False}}),
    )
    reloaded = repo.get_job(job.id)
    assert reloaded is not None
    assert reloaded.diagnostics_json == json.dumps({"chunking": {"chunked": False}})

    repo.mark_done(
        job.id,
        raw_text="full transcript",
        summary_md="summary",
        transcript_source="whisper",
        diagnostics_json=json.dumps({"chunking": {"chunked": True, "num_chunks": 2}}),
    )
    reloaded = repo.get_job(job.id)
    assert reloaded is not None
    assert json.loads(reloaded.diagnostics_json)["chunking"]["num_chunks"] == 2


# ---------------------------------------------------------------------------
# v11 regression — same class of bug the v6/v7/v8/v9/v10 tests above guard
# against: a DB that already ran v1-v10 (every real pre-existing install as
# of the summary-time frame-analysis feature) must pick up ONLY v11 on the
# next start, and the actual write path (repo.set_moment_findings) must work
# against the freshly-upgraded schema.
# ---------------------------------------------------------------------------


def test_v11_applies_alone_on_a_db_already_at_v10(fresh_engine) -> None:
    """Simulates every real pre-existing daemon install: stop the runner at
    v10, then upgrade — only v11 should apply, and moment_findings_json must
    land without touching anything else."""
    v1_through_v10 = [m for m in MIGRATIONS if m[0] <= 10]
    assert [v for v, _ in v1_through_v10] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(_MIGRATIONS_TABLE_DDL)
        cur.close()
        for version, migration in v1_through_v10:
            migration(raw)
            _record_applied(raw, version)
        raw.commit()
    finally:
        raw.close()

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_before = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "moment_findings_json" not in cols_before

    applied = run_migrations(fresh_engine)
    assert applied == [11, 12, 13, 14, 15]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_after = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "moment_findings_json" in cols_after

    # End-to-end: the actual write path this column exists for.
    job = repo.create_job(url="https://x", kind="youtube")
    findings = [
        {
            "seconds": 12.0,
            "timecode": "00:12",
            "phrase": "this cream",
            "category": "object",
            "finding": "A red tub labeled 'ACME Cream 200ml'.",
            "frame_url": f"/jobs/{job.id}/frames/t12/frame_02.jpg",
        }
    ]
    repo.set_moment_findings(job.id, moment_findings_json=json.dumps(findings))
    reloaded = repo.get_job(job.id)
    assert reloaded is not None
    assert json.loads(reloaded.moment_findings_json) == findings

    # Unconditional write, unlike diagnostics_json: a retry that found
    # nothing must be able to clear a previous run's stale findings.
    repo.set_moment_findings(job.id, moment_findings_json=None)
    reloaded = repo.get_job(job.id)
    assert reloaded is not None
    assert reloaded.moment_findings_json is None


# ---------------------------------------------------------------------------
# v12 regression — same class of bug the v6-v11 tests above guard against: a
# DB that already ran v1-v11 (every real pre-existing install as of the
# media-frame-source feature) must pick up ONLY v12 on the next start, and
# the actual write path (repo.create_job persisting media_url) must work
# against the freshly-upgraded schema.
# ---------------------------------------------------------------------------


def test_v12_applies_alone_on_a_db_already_at_v11(fresh_engine) -> None:
    """Simulates every real pre-existing daemon install: stop the runner at
    v11, then upgrade — only v12 should apply, and media_url must land
    without touching anything else. Every pre-existing row gets
    media_url=NULL (no ALTER TABLE ... DEFAULT, just NULL — same as every
    other nullable column added since v3)."""
    v1_through_v11 = [m for m in MIGRATIONS if m[0] <= 11]
    assert [v for v, _ in v1_through_v11] == list(range(1, 12))

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(_MIGRATIONS_TABLE_DDL)
        cur.close()
        for version, migration in v1_through_v11:
            migration(raw)
            _record_applied(raw, version)
        raw.commit()

        # Seed a pre-existing row the way v1 would have (before media_url
        # existed at all) so we can assert it reads back as NULL, not an
        # error, after the upgrade.
        cur = raw.cursor()
        cur.execute(
            "INSERT INTO job (id, url, kind, status, created_at, updated_at) "
            "VALUES ('legacy1', 'https://example.com/page', 'media', 'done', "
            "'2024-01-01T00:00:00', '2024-01-01T00:00:00')"
        )
        raw.commit()
    finally:
        raw.close()

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_before = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "media_url" not in cols_before

    applied = run_migrations(fresh_engine)
    assert applied == [12, 13, 14, 15]

    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA table_info(job)")
        cols_after = {row[1] for row in cur.fetchall()}
    finally:
        raw.close()
    assert "media_url" in cols_after

    legacy = repo.get_job("legacy1")
    assert legacy is not None
    assert legacy.media_url is None

    # End-to-end: the actual write path this column exists for.
    job = repo.create_job(
        url="https://example.com/article",
        kind="media",
        media_url="https://cdn.example.com/signed/video.mp4?exp=123",
    )
    reloaded = repo.get_job(job.id)
    assert reloaded is not None
    assert reloaded.media_url == "https://cdn.example.com/signed/video.mp4?exp=123"

    # Non-media jobs never get one, even if nobody passes it explicitly —
    # the default is None, which reads identically to "nothing to use".
    page_job = repo.create_job(url="https://example.com/other", kind="page")
    reloaded_page = repo.get_job(page_job.id)
    assert reloaded_page is not None
    assert reloaded_page.media_url is None


def test_pragmas_are_applied(fresh_engine) -> None:
    """journal_mode=WAL etc. must hold after migrations run."""
    run_migrations(fresh_engine)
    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("PRAGMA journal_mode")
        mode = cur.fetchone()[0]
        # WAL is the goal, but in-memory DBs collapse to "memory". For file-
        # backed test DBs we expect WAL.
        assert str(mode).lower() == "wal"

        cur.execute("PRAGMA foreign_keys")
        assert int(cur.fetchone()[0]) == 1
    finally:
        raw.close()


def test_v13_applies_alone_on_a_db_already_at_v12(fresh_engine) -> None:
    """A DB at v12 picks up only v13; the sniffed-stream columns read back
    NULL on old rows and round-trip through the repo write paths."""
    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(_MIGRATIONS_TABLE_DDL)
        cur.close()
        for version, migration in MIGRATIONS:
            if version <= 12:
                migration(raw)
                _record_applied(raw, version)
        cur = raw.cursor()
        cur.execute(
            "INSERT INTO job (id, url, kind, status, created_at, updated_at) "
            "VALUES ('legacy13', 'https://example.com/p', 'media', 'done', "
            "'2024-01-01T00:00:00', '2024-01-01T00:00:00')"
        )
        raw.commit()
    finally:
        raw.close()

    assert run_migrations(fresh_engine) == [13, 14, 15]

    legacy = repo.get_job("legacy13")
    assert legacy is not None
    assert legacy.media_headers_json is None
    assert legacy.media_frame_url is None
    assert legacy.media_selection_json is None

    job = repo.create_job(
        url="https://example.com/movie",
        kind="media",
        media_url="https://cdn.example/a/index.m3u8",
        media_headers_json='{"Referer":"https://player.example/"}',
    )
    repo.set_media_resolution(
        job.id,
        media_frame_url="https://cdn.example/master.m3u8",
        media_selection_json='{"audio_name":"German Original"}',
    )
    reloaded = repo.get_job(job.id)
    assert reloaded is not None
    assert json.loads(reloaded.media_headers_json or "{}") == {"Referer": "https://player.example/"}
    assert reloaded.media_frame_url == "https://cdn.example/master.m3u8"
    assert json.loads(reloaded.media_selection_json or "{}")["audio_name"] == "German Original"


def test_v15_applies_alone_on_a_db_already_at_v14(fresh_engine) -> None:
    """A DB at v14 picks up only v15; speaker_names_json reads NULL on old
    rows and is cleared when a new transcript is persisted."""
    raw = fresh_engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(_MIGRATIONS_TABLE_DDL)
        cur.close()
        for version, migration in MIGRATIONS:
            if version <= 14:
                migration(raw)
                _record_applied(raw, version)
        cur = raw.cursor()
        cur.execute(
            "INSERT INTO job (id, url, kind, status, created_at, updated_at) "
            "VALUES ('legacy15', 'https://example.com/p', 'media', 'done', "
            "'2024-01-01T00:00:00', '2024-01-01T00:00:00')"
        )
        raw.commit()
    finally:
        raw.close()

    assert run_migrations(fresh_engine) == [15]
    legacy = repo.get_job("legacy15")
    assert legacy is not None
    assert legacy.speaker_names_json is None

    repo.set_speaker_names("legacy15", {"0": "Ann"})
    assert json.loads(repo.get_job("legacy15").speaker_names_json or "{}") == {"0": "Ann"}
    repo.set_extracted("legacy15", raw_text="x", transcript_source="whisper")
    assert repo.get_job("legacy15").speaker_names_json is None
