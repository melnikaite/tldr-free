"""High-level CRUD over Job + Message.

Public surface:

    create_job(*, url, kind, title=None) -> Job
    update_status(job_id, *, status, progress_stage=None, error=None) -> None
    mark_done(job_id, *, raw_text, summary_md, transcript_source, ...) -> None
    mark_failed(job_id, *, error) -> None
    get_job(job_id) -> Job | None
    list_jobs(*, status=None, kind=None, since=None, url=None, q=None, limit, offset)
        -> tuple[list[Job], int]
    delete_job(job_id) -> None                  # cascades into Message
    find_pending_for_restart() -> list[Job]     # status in {queued, running}

All functions open their own short-lived session through ``session_scope`` so
callers (FastAPI handlers, workers) don't have to thread a Session around.

Datetimes use ``storage.db.utcnow()`` (timezone-aware UTC) for default
values, matching the SQLModel pattern in ``db.py``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from nanoid import generate as _nanoid_generate
from sqlalchemy import exists, func, or_
from sqlalchemy.orm import defer
from sqlmodel import select

from src.storage.db import (
    Job,
    JobViewState,
    Message,
    PageViewState,
    session_scope,
    utcnow,
)
from src.workers.broker import get_stage_percent

log = logging.getLogger(__name__)

# nanoid: URL-safe alphabet, 12 chars (~71 bits — collision-safe at our scale).
_ID_LENGTH = 12

# Sentinel distinguishing "caller didn't pass transcript_missing_seconds"
# (leave the column alone) from "caller passed None" (clear it explicitly).
# Every other optional kwarg here uses "None means leave alone" because
# those values never legitimately regress from known back to unknown — but
# transcript_missing_seconds DOES: a retried job that gets full coverage on
# its second attempt must be able to clear a shortfall a first attempt left
# behind, not have it stick forever because "not None" was already true.
_UNSET: Any = object()


def _new_id() -> str:
    return str(_nanoid_generate(size=_ID_LENGTH))


def generate_job_id() -> str:
    """Public wrapper around ``_new_id`` for callers outside this module
    that need to mint a job id BEFORE the row exists — currently only
    ``storage.bundle``'s import path, which must know the new id up front
    to rewrite frame_url references and place frame files under it before
    the row itself is inserted (see ``insert_imported_job``)."""
    return _new_id()


# ---------------------------------------------------------------------------
# Create / update
# ---------------------------------------------------------------------------


def create_job(
    *,
    url: str,
    kind: str,
    title: str | None = None,
    progress_stage: str | None = None,
    alt_media_candidates_json: str | None = None,
    media_url: str | None = None,
    media_headers_json: str | None = None,
) -> Job:
    """Insert a fresh Job row in ``status='running'`` and return it.

    ``alt_media_candidates_json`` is the pre-serialised JSON payload
    discovered by the extension's page scanner (see the column comment
    on ``Job.alt_media_candidates_json``). Persisted only at create time
    — we don't re-scan a page after the job exists.

    ``media_url`` is the actual playable video URL for a ``kind=media``
    job (see ``Job.media_url`` / migration v12) — ``None`` for every other
    kind. Persisted only at create time, same as ``alt_media_candidates_json``
    — never updated afterwards, never re-derived from a later request.

    Emits ``job_event("created", …)`` so the Library renders the row instantly
    without polling.
    """
    now = utcnow()
    job = Job(
        id=_new_id(),
        url=url,
        kind=kind,
        status="running",
        title=title,
        progress_stage=progress_stage,
        alt_media_candidates_json=alt_media_candidates_json,
        media_url=media_url,
        media_headers_json=media_headers_json,
        created_at=now,
        added_at=now,
        updated_at=now,
    )
    with session_scope() as session:
        session.add(job)
        session.flush()
        session.refresh(job)
        # Detach so the returned object is usable after the session closes.
        session.expunge(job)
    _emit_created(job.id)
    return job


def insert_imported_job(
    *,
    job_id: str,
    url: str,
    kind: str,
    title: str | None,
    duration_seconds: int | None,
    created_at: datetime,
    completed_at: datetime | None,
    raw_text: str | None,
    summary_md: str | None,
    transcript_source: str | None,
    video_id: str | None,
    transcript_language: str | None,
    raw_segments_json: str | None,
    alt_media_candidates_json: str | None,
    messages: list[dict[str, Any]],
    translations: list[dict[str, Any]],
    transcript_missing_seconds: float | None = None,
    diagnostics_json: str | None = None,
    moment_findings_json: str | None = None,
    speaker_names_json: str | None = None,
) -> Job:
    """Insert a fully-formed Job (plus its Messages + TranscriptTranslations)
    as one atomic transaction — used by ``storage.bundle`` when importing an
    exported bundle onto a new machine.

    ``job_id`` is caller-minted (see ``generate_job_id``) rather than
    generated here: the caller (``bundle.import_bundle``) needs the new id
    up front to rewrite frame_url references and place frame files on disk
    BEFORE this call, so the id has to exist before the row does.

    Always ``status="done"`` / ``progress_stage=None`` / ``error=None`` —
    the contract guarantees only ``status=="done"`` jobs are ever exported
    (see ``bundle.export_jobs``), so anything reaching here is, by
    definition, a finished job being replayed onto a new machine, not one
    resuming in-flight work it never actually did here.

    ``created_at`` is taken from the bundle (preserves "when the material
    was processed" on the exporting machine); ``added_at`` is always set to
    ``now`` here — this row is appearing on THIS machine right now,
    regardless of how old the material is. That's what keeps the retention
    sweep (which now runs on ``added_at``, see ``delete_jobs_older_than``)
    from deleting a freshly imported archive of old jobs on its very next
    pass.

    ``messages`` is a list of ``{"role", "content", "created_at",
    "frame_refs_json"}`` dicts, already in the order they should get
    (ascending) ids in — this function inserts them in list order inside
    the same transaction as the Job row, so autoincrement ids come out
    monotonic. ``translations`` is a list of ``{"language_code", "text",
    "status", "error", "created_at", "updated_at"}`` dicts (only ``done``
    and ``partial`` translations are ever exported — see
    ``list_done_translations``), always inserted with
    ``progress_percent=100``. ``status`` is whitelisted to ``"done"``/
    ``"partial"`` here too (defense-in-depth on top of
    ``storage.bundle._build_translations``, which is the real boundary for
    untrusted bundle content) — anything else defaults to ``"done"`` and
    drops ``error`` with it, since an out-of-set value would make
    ``GET /jobs/{id}`` 500 forever for this job (it's a pydantic
    ``Literal``), and a live status like ``"running"`` would make
    ``re_enqueue_running_on_startup`` start re-translating an imported job
    that has no worker for it.

    All-or-nothing: if anything inside the transaction raises, the Job and
    every Message/TranscriptTranslation for it roll back together — no
    half-written job survives. The caller is expected to call this once
    per job and catch failures per-job so one bad job in a batch doesn't
    abort the rest (see ``bundle.import_bundle``).

    ``transcript_missing_seconds`` round-trips the exporting machine's
    coverage-shortfall flag (see ``workers/transcribe.py``); ``None`` for
    every bundle written before that column existed, same as a Whisper job
    whose coverage came back complete — an old bundle just can't say which,
    and treats them identically (no shortfall shown).

    ``diagnostics_json`` round-trips the exporting machine's persisted
    Whisper diagnostic record (see ``Job.diagnostics_json`` / migration
    v10) verbatim — it was already scrubbed of cookies/transcript text at
    write time (see ``workers/transcribe.TranscribeDiagnostics``), so no
    further sanitisation is needed on import. ``None`` for every bundle
    written before this column existed, or for a non-Whisper job.

    ``moment_findings_json`` round-trips the exporting machine's persisted
    summary-time visual findings (see ``Job.moment_findings_json`` /
    migration v11). The caller (``bundle._build_moment_findings_json``) has
    already rewritten every entry's ``frame_url`` to this ``job_id`` — same
    division of labour as ``messages``' ``frame_refs_json`` above, this
    function just stores what it's handed. ``None`` for every bundle
    written before this column existed, or for a job that had no findings.

    ``media_url`` (migration v12) is deliberately NOT a parameter here and
    every imported job gets ``media_url=None`` regardless of what the
    exporting machine had — see that migration's docstring for why it's
    excluded from the bundle in the first place (frequently a signed/
    expiring CDN URL, closer to a credential than a public address). An
    imported media job simply has no frame-analysis source URL to resolve
    until it's re-summarized, same as any pre-migration-v12 row.

    Emits ``job_event("created", …)`` same as ``create_job`` so an open
    Library page renders the imported row live.
    """
    from src.storage.db import TranscriptTranslation

    now = utcnow()
    job = Job(
        id=job_id,
        url=url,
        kind=kind,
        status="done",
        title=title,
        duration_seconds=duration_seconds,
        created_at=created_at,
        added_at=now,
        updated_at=now,
        completed_at=completed_at,
        error=None,
        progress_stage=None,
        raw_text=raw_text,
        summary_md=summary_md,
        transcript_source=transcript_source,
        video_id=video_id,
        transcript_language=transcript_language,
        # media_url intentionally omitted — see docstring above.
        raw_segments_json=raw_segments_json,
        alt_media_candidates_json=alt_media_candidates_json,
        transcript_missing_seconds=transcript_missing_seconds,
        diagnostics_json=diagnostics_json,
        moment_findings_json=moment_findings_json,
        speaker_names_json=speaker_names_json,
    )
    with session_scope() as session:
        session.add(job)
        session.flush()  # job.id becomes a valid FK target for what follows

        for m in messages:
            session.add(
                Message(
                    job_id=job.id,
                    role=m["role"],
                    content=m["content"],
                    created_at=m.get("created_at") or now,
                    frame_refs_json=m.get("frame_refs_json"),
                )
            )
        for t in translations:
            # Whitelist, not a default-if-missing: a stored row's status
            # must be one pydantic's ``TranscriptTranslationSummary``
            # Literal actually accepts, or `GET /jobs/{id}` 500s for this
            # job permanently (see ``storage.bundle._build_translations``,
            # which already normalises this for the real import path —
            # this is defense-in-depth for any other caller of this
            # function). Older bundles (pre-``partial`` status) never
            # wrote a "status" field at all — everything they exported
            # WAS ``done`` by construction, so that's the safe default too.
            status = t.get("status")
            if status not in ("done", "partial"):
                status = "done"
            session.add(
                TranscriptTranslation(
                    job_id=job.id,
                    language_code=t["language_code"],
                    status=status,
                    text=t.get("text"),
                    error=t.get("error") if status == "partial" else None,
                    progress_percent=100,
                    created_at=t.get("created_at") or now,
                    updated_at=t.get("updated_at") or now,
                )
            )
        session.flush()
        session.refresh(job)
        session.expunge(job)
    _emit_created(job.id)
    return job


def update_status(
    job_id: str,
    *,
    status: str,
    progress_stage: str | None = None,
    error: str | None = None,
    queued_reason: str | None = _UNSET,
) -> None:
    """Update status (and optionally progress_stage / error) on an existing job.

    ``queued_reason`` uses the same ``_UNSET`` sentinel as
    ``transcript_missing_seconds`` on ``mark_done``/``set_extracted``, for the
    same reason: unlike ``progress_stage``/``error`` above (where "don't
    touch" and "clear to falsy" don't need distinguishing), a job's queued
    reason legitimately regresses from set back to unset — the Whisper
    runner clears it explicitly (passing ``None``) the moment a job actually
    resumes, and that has to be distinguishable from every other caller that
    simply doesn't know or care about this field and shouldn't blow away a
    value already on the row.

    Emits ``job_event("updated", …)`` for the Library/sidebar.
    """
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found")
        job.status = status
        if progress_stage is not None:
            job.progress_stage = progress_stage
        if error is not None:
            job.error = error
        if queued_reason is not _UNSET:
            job.queued_reason = queued_reason
        job.updated_at = utcnow()
        session.add(job)
    _emit_updated(job_id)


def mark_done(
    job_id: str,
    *,
    raw_text: str,
    summary_md: str,
    transcript_source: str,
    title: str | None = None,
    duration_seconds: int | None = None,
    video_id: str | None = None,
    transcript_language: str | None = None,
    raw_segments_json: str | None = None,
    transcript_missing_seconds: float | None = _UNSET,
    diagnostics_json: str | None = None,
) -> None:
    """Finalise a job with status=done, persisting all extracted fields.

    ``transcript_language`` is the ISO-639-1 code of the source transcript.
    Setting it here AND in ``set_extracted`` is redundant on the happy path,
    but ``set_extracted`` is what catches mid-pipeline failures (summary
    errors after transcription succeeded), so both paths persist it.

    ``transcript_missing_seconds`` (see ``workers/transcribe.py``'s coverage
    check) is only ever passed by the Whisper runner; the fast-path pipeline
    never passes it and the column stays untouched (``None`` forever) for
    those jobs. When the Whisper runner DOES pass it — even explicitly
    ``None``, meaning "checked, fully covered" — it's written unconditionally
    so a successful retry can clear a shortfall a previous attempt left set.

    ``diagnostics_json`` (see ``Job.diagnostics_json`` / migration v10) is
    the same Whisper-only, "leave untouched when the caller doesn't pass
    it" shape as ``raw_segments_json`` — only written when not ``None``, so
    a non-Whisper caller (or a Whisper retry that somehow produced no
    diagnostics) never clobbers a previously-recorded value with nothing.

    Emits ``job_event("updated", …)`` so the Library row flips to done with the
    final title in one event.
    """
    now = utcnow()
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found")
        job.status = "done"
        job.raw_text = raw_text
        job.summary_md = summary_md
        job.transcript_source = transcript_source
        if title is not None:
            job.title = title
        if duration_seconds is not None:
            job.duration_seconds = duration_seconds
        if video_id is not None:
            job.video_id = video_id
        if transcript_language is not None:
            job.transcript_language = transcript_language
        if raw_segments_json is not None:
            job.raw_segments_json = raw_segments_json
        if transcript_missing_seconds is not _UNSET:
            job.transcript_missing_seconds = transcript_missing_seconds
        if diagnostics_json is not None:
            job.diagnostics_json = diagnostics_json
        job.completed_at = now
        job.updated_at = now
        job.error = None
        job.progress_stage = None
        session.add(job)
    _emit_updated(job_id)


def set_extracted(
    job_id: str,
    *,
    raw_text: str,
    transcript_source: str,
    title: str | None = None,
    video_id: str | None = None,
    transcript_language: str | None = None,
    raw_segments_json: str | None = None,
    transcript_missing_seconds: float | None = _UNSET,
    diagnostics_json: str | None = None,
) -> None:
    """Persist extraction output mid-pipeline (before the summary call).

    Used by both the synchronous fast-path pipeline and the Whisper runner so
    that raw_text + transcript_source + video_id are saved on the row even if
    the summary call later fails or the daemon restarts. Does NOT touch
    ``status`` — that's the caller's responsibility (typically remains
    ``running`` with ``progress_stage='ready'`` or ``'summarizing'``).

    ``title`` overwrites the existing value when provided — the caller is
    expected to pass a more authoritative source (e.g. yt-dlp metadata) than
    whatever the extension guessed at job-creation time.

    ``transcript_missing_seconds`` — see ``mark_done``'s docstring; same
    "unconditional write when passed, untouched when omitted" contract.

    ``diagnostics_json`` — see ``mark_done``'s docstring; written mid-
    pipeline here (same as ``transcript_missing_seconds``) so the record
    survives even if the later summary call fails.

    Emits ``job_event("updated", …)`` — this is the path that surfaces the
    canonical YouTube title to the Library mid-pipeline.
    """
    now = utcnow()
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found")
        job.raw_text = raw_text
        job.transcript_source = transcript_source
        if title is not None:
            job.title = title
        if video_id is not None:
            job.video_id = video_id
        if transcript_language is not None:
            job.transcript_language = transcript_language
        if raw_segments_json is not None:
            job.raw_segments_json = raw_segments_json
        # A new transcript may number speakers differently.
        job.speaker_names_json = None
        if transcript_missing_seconds is not _UNSET:
            job.transcript_missing_seconds = transcript_missing_seconds
        if diagnostics_json is not None:
            job.diagnostics_json = diagnostics_json
        job.updated_at = now
        session.add(job)
    _emit_updated(job_id)


def set_speaker_names(job_id: str, names: dict[str, str]) -> None:
    """Replace the job's speaker-name map (empty dict clears it). Does not
    bump ``updated_at`` (Library sort order); emits ``updated`` so other
    open surfaces refetch."""
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found")
        job.speaker_names_json = (
            json.dumps(names, ensure_ascii=False, sort_keys=True) if names else None
        )
        session.add(job)
    _emit_updated(job_id)


def mark_failed(job_id: str, *, error: str) -> None:
    """Move a job into status=failed with an error message.

    Emits ``job_event("updated", …)``.
    """
    now = utcnow()
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found")
        job.status = "failed"
        job.error = error
        job.updated_at = now
        job.completed_at = now
        session.add(job)
    _emit_updated(job_id)


def reset_for_retry(job_id: str) -> None:
    """Move a failed job back into ``status=running`` with a clean error/progress.

    ``audio_path`` and ``audio_duration_seconds`` are intentionally preserved
    so the Whisper worker can skip re-downloading on retry.

    Emits ``job_event("updated", …)``.
    """
    now = utcnow()
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found")
        job.status = "running"
        job.progress_stage = "extracting"
        job.error = None
        job.completed_at = None
        job.updated_at = now
        session.add(job)
    _emit_updated(job_id)


def set_audio(
    job_id: str,
    *,
    audio_path: str | None,
    audio_duration_seconds: float | None = None,
) -> None:
    """Persist (or clear) the locally cached audio file path for a job.

    Set after a successful yt-dlp download so a later retry of the same job
    can skip re-downloading. Cleared (with ``audio_path=None``) by the
    Whisper worker after ``mark_done`` and by ``delete_job``.

    Does NOT emit a job event — ``audio_path`` is internal plumbing the UI
    doesn't render. Skipping the publish keeps the global stream quiet.
    """
    now = utcnow()
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found")
        job.audio_path = audio_path
        if audio_duration_seconds is not None or audio_path is None:
            job.audio_duration_seconds = audio_duration_seconds
        job.updated_at = now
        session.add(job)


def set_media_resolution(
    job_id: str,
    *,
    media_frame_url: str | None,
    media_selection_json: str | None,
    duration_seconds: int | None = None,
) -> None:
    """Persist what ``workers/stream_resolve.py`` picked for a sniffed
    stream (migration v13): the URL frame fetches should use and the chosen
    audio/subtitle renditions. Does NOT emit a job event — the next
    status/extracted update publishes the row anyway.
    """
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found")
        job.media_frame_url = media_frame_url
        job.media_selection_json = media_selection_json
        if duration_seconds is not None:
            job.duration_seconds = duration_seconds
        job.updated_at = utcnow()
        session.add(job)


def set_moment_findings(job_id: str, *, moment_findings_json: str | None) -> None:
    """Persist the summary-time frame-analysis step's visual findings (see
    ``Job.moment_findings_json`` / migration v11).

    Called by ``workers/pipeline.py`` once the step finishes, BEFORE the
    summarization call itself — so the record survives even if the summary
    call that follows fails partway through, same reasoning as
    ``diagnostics_json`` being written at ``set_extracted`` time rather than
    only at ``mark_done``.

    Unlike ``diagnostics_json`` (only ever written when not ``None``, so a
    caller that didn't compute one never clobbers a previous value),
    ``moment_findings_json`` is written unconditionally, including
    ``None`` — a job re-processed from scratch (retry) that this time found
    no relevant moments (or none at all) must be able to clear out a
    previous run's stale findings, not have them linger forever.

    Emits ``job_event("updated", …)`` so a client watching the Library
    picks up the findings without a page reload once ``GET /jobs/{id}``
    is re-fetched.
    """
    now = utcnow()
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found")
        job.moment_findings_json = moment_findings_json
        job.updated_at = now
        session.add(job)
    _emit_updated(job_id)


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


def get_job(job_id: str) -> Job | None:
    """Return the Job row by id, or None if missing. Detached from any session."""
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            return None
        session.expunge(job)
        return job


def job_summary_dict(job: Job) -> dict[str, Any]:
    """JSON-ready snapshot of a Job, matching the JobSummary API shape.

    Used internally by ``_emit_*`` to publish ``job_event(...)`` into the
    global event broker. The /events stream forwards this payload to the
    Library so rows reflect title/status changes without a round-trip.
    """
    return {
        "id": job.id,
        "url": job.url,
        "kind": job.kind,
        "status": job.status,
        "title": job.title,
        "duration_seconds": job.duration_seconds,
        "progress_stage": job.progress_stage,
        "progress_percent": get_stage_percent(job.id),
        "transcript_source": job.transcript_source,
        "transcript_language": getattr(job, "transcript_language", None),
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "added_at": job.added_at.isoformat() if getattr(job, "added_at", None) else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }


def recent_transcribe_diagnostics(limit: int = 50) -> list[dict[str, Any]]:
    """Parsed ``diagnostics_json`` of the most recently completed jobs
    (newest first) that have one — read by the transcribing-percent
    estimate (workers/transcribe_progress.py) to learn the ASR speed.
    Rows that don't parse are skipped."""
    with session_scope() as session:
        rows = session.exec(
            select(Job.diagnostics_json)
            .where(Job.diagnostics_json.is_not(None))  # type: ignore[union-attr]
            .order_by(Job.completed_at.desc())  # type: ignore[union-attr]
            .limit(limit)
        ).all()
    out: list[dict[str, Any]] = []
    for raw in rows:
        try:
            parsed = json.loads(raw) if raw else None
        except (TypeError, ValueError):
            continue
        if isinstance(parsed, dict):
            out.append(parsed)
    return out


def list_translations(job_id: str) -> list[Any]:
    """Return cached translation summaries for ``job_id``.

    Empty list when no translation has been requested. Returned as plain
    dicts (Pydantic in the API layer coerces them into the
    ``TranscriptTranslationSummary`` schema).
    """
    from src.storage.db import TranscriptTranslation

    with session_scope() as session:
        rows = session.exec(
            select(TranscriptTranslation).where(TranscriptTranslation.job_id == job_id)
        ).all()
        return [
            {
                "language_code": r.language_code,
                "status": r.status,
                "progress_percent": int(r.progress_percent),
                "error": r.error,
            }
            for r in rows
        ]


def get_translation(job_id: str, language_code: str) -> dict[str, Any] | None:
    """Return a single cached translation row (or ``None`` if absent).

    Returns the full text in ``"text"`` — used by ``GET /transcript`` to
    serve the body. Callers must check ``status in ("done", "partial")``
    before relying on the text — queued/running/failed rows may carry a
    checkpointed in-progress text kept for retries.
    """
    from src.storage.db import TranscriptTranslation

    with session_scope() as session:
        row = session.get(TranscriptTranslation, (job_id, language_code))
        if row is None:
            return None
        return {
            "language_code": row.language_code,
            "status": row.status,
            "progress_percent": int(row.progress_percent),
            "text": row.text,
            "error": row.error,
        }


def list_done_translations(job_id: str) -> list[dict[str, Any]]:
    """Return this job's cached translations that carry real text — i.e.
    ``done`` OR ``partial`` — together with the full ``text`` and both
    timestamps.

    Used only by ``storage.bundle`` when packing an export bundle: the
    sidepanel-facing ``list_translations``/``get_translation`` above
    intentionally omit ``text`` (list) or timestamps (both) because
    nothing in the live UI needs them; the export format needs both, and
    only ever wants translations that carry actual text (queued/running/
    failed rows have none worth exporting). A ``partial`` translation has
    text too — some lines are just left in the source language — so it's
    exported the same as a fully ``done`` one; the receiving machine gets
    the ``status``/``error`` fields via ``_build_translations`` and can
    still see it was incomplete.
    """
    from src.storage.db import TranscriptTranslation

    with session_scope() as session:
        rows = session.exec(
            select(TranscriptTranslation).where(
                TranscriptTranslation.job_id == job_id,
                TranscriptTranslation.status.in_(("done", "partial")),  # type: ignore[attr-defined]
            )
        ).all()
        return [
            {
                "language_code": r.language_code,
                "text": r.text,
                "status": r.status,
                "error": r.error,
                "created_at": r.created_at,
                "updated_at": r.updated_at,
            }
            for r in rows
        ]


# ---------------------------------------------------------------------------
# Event publishing — every write function below runs one of these as a
# side effect so callers don't have to remember. Late import keeps the
# storage layer free of any compile-time dependency on workers/.
# Failures are swallowed: a transient broker hiccup must not roll back the
# DB write the user just made.
# ---------------------------------------------------------------------------


def _publish_job_event(action: str, payload: dict[str, Any]) -> None:
    try:
        from src.workers.broker import get_event_broker, job_event
    except Exception:
        return
    with contextlib.suppress(Exception):
        get_event_broker().publish(job_event(action, payload))


def _emit_created(job_id: str) -> None:
    job = get_job(job_id)
    if job is not None:
        _publish_job_event("created", job_summary_dict(job))


def _emit_updated(job_id: str) -> None:
    job = get_job(job_id)
    if job is not None:
        _publish_job_event("updated", job_summary_dict(job))


def _emit_deleted(job_id: str) -> None:
    _publish_job_event("deleted", {"id": job_id})


def _escape_like(value: str) -> str:
    """Escape SQLite ``LIKE`` metacharacters (``%``, ``_``, and the escape
    character itself) so user-typed search text is matched literally rather
    than as a pattern. Paired with ``.like(..., escape="\\\\")`` at the call
    site, which declares ``\\`` as the escape character for the query."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def list_jobs(
    *,
    status: str | Iterable[str] | None = None,
    kind: str | Iterable[str] | None = None,
    since: datetime | None = None,
    url: str | None = None,
    q: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Job], int]:
    """List jobs filtered by status / kind / since / url / q, with pagination.

    ``status`` accepts either a single string ("queued") or an iterable
    (["queued", "running"]) — the comma-split form from the API maps cleanly
    to the latter. ``kind`` accepts the same two shapes.

    ``url`` does an exact match. Used by the extension to look up whether the
    current tab has already been summarized.

    ``q`` is a case-insensitive substring search combined with every other
    filter via AND — it narrows whatever ``status``/``kind``/``since``/``url``
    already selected, rather than being a separate search mode. It matches
    across ``Job.title``, ``Job.summary_md``, ``Job.raw_text``, OR any cached
    ``transcript_translation.text`` for the job, in ANY language — searching
    only the original transcript would miss a phrase the user read in a
    translation. The translation check is a single
    ``EXISTS (SELECT 1 FROM transcript_translation WHERE job_id = job.id AND
    py_lower(text) LIKE py_lower(:q))`` correlated subquery, which covers
    every language present for a job without enumerating languages anywhere
    in code — a job with 5 cached translations costs the same one EXISTS
    check as a job with none. It does not filter by translation ``status``:
    if text is stored, it is searchable. That includes the text a
    queued/running/failed row keeps so a retry can continue — hiding it
    would drop the job from search results for the duration of a retry.
    ``%``/``_`` in ``q`` are escaped (see ``_escape_like``) so they match
    literally instead of acting as wildcards.

    Case-insensitivity goes through ``py_lower`` (``storage/db.py``'s
    ``_install_functions``, a ``str.lower()`` registered on every SQLite
    connection as a scalar function), NOT SQLite's own ``LIKE`` — SQLite's
    built-in ``LIKE`` only case-folds ASCII, so it silently fails to match
    e.g. Cyrillic or German-umlaut text typed in a different case than
    what's stored, which is close to unusable for a library that's largely
    non-English. ``py_lower(col) LIKE py_lower(:pattern) ESCAPE '\\'`` fixes
    every script in one move, still with no per-language logic. Do not
    "simplify" this back to a bare ``.like()`` — that would silently regress
    non-ASCII search back to case-sensitive.

    A plain scan of these columns (through ``py_lower``, so not sargable —
    no index can be used) is the right call at the library's current scale:
    measured at ~2.6 MB of total searchable text (raw_text + summaries +
    translations) across the live library, this full four-way query runs in
    ~21 ms. SQLite FTS5 would add a migration, a shadow index kept in sync
    via triggers, and tokenizer/language decisions — worth it at 10x+ this
    size, not before. Revisit if the library ever grows an order of
    magnitude.

    Returns a (rows, total_count) tuple where ``total_count`` is the number of
    rows matching the filters *before* pagination (so the UI can render proper
    pagination controls).
    """
    with session_scope() as session:
        base_stmt = select(Job)
        count_stmt: Any = select(func.count()).select_from(Job)

        if status is not None:
            statuses = [status] if isinstance(status, str) else list(status)
            base_stmt = base_stmt.where(Job.status.in_(statuses))  # type: ignore[attr-defined]
            count_stmt = count_stmt.where(Job.status.in_(statuses))  # type: ignore[attr-defined]
        if kind is not None:
            kinds = [kind] if isinstance(kind, str) else list(kind)
            base_stmt = base_stmt.where(Job.kind.in_(kinds))  # type: ignore[attr-defined]
            count_stmt = count_stmt.where(Job.kind.in_(kinds))  # type: ignore[attr-defined]
        if since is not None:
            base_stmt = base_stmt.where(Job.created_at >= since)
            count_stmt = count_stmt.where(Job.created_at >= since)
        if url is not None:
            base_stmt = base_stmt.where(Job.url == url)
            count_stmt = count_stmt.where(Job.url == url)
        if q:
            from src.storage.db import TranscriptTranslation

            # Both sides go through py_lower (storage/db.py's
            # _install_functions) — SQLite's bare LIKE only case-folds
            # ASCII, so comparing raw columns against a raw pattern would
            # silently miss e.g. 'Мозг'/'мозг' or 'Über'/'über'. See this
            # function's docstring for the full reasoning.
            pattern = func.py_lower(f"%{_escape_like(q)}%")
            translation_hit = exists(
                select(TranscriptTranslation.job_id).where(
                    TranscriptTranslation.job_id == Job.id,
                    func.py_lower(TranscriptTranslation.text).like(pattern, escape="\\"),
                )
            )
            content_filter = or_(
                func.py_lower(Job.title).like(pattern, escape="\\"),
                func.py_lower(Job.summary_md).like(pattern, escape="\\"),
                func.py_lower(Job.raw_text).like(pattern, escape="\\"),
                translation_hit,
            )
            base_stmt = base_stmt.where(content_filter)
            count_stmt = count_stmt.where(content_filter)

        total = int(session.exec(count_stmt).one())

        # Skip the heavyweight text columns — list view never reads them, and
        # raw_text can be megabytes per row. Cuts the SQLite read + Python
        # decode time on long videos by orders of magnitude. The deferred
        # columns become inaccessible after expunge() — that's intentional;
        # callers who need them must use get_job(id).
        ordered = (
            base_stmt.options(
                defer(Job.raw_text),  # type: ignore[arg-type]
                defer(Job.summary_md),  # type: ignore[arg-type]
                defer(Job.error),  # type: ignore[arg-type]
            )
            .order_by(Job.created_at.desc())  # type: ignore[attr-defined]
            .offset(offset)
            .limit(limit)
        )
        rows = list(session.exec(ordered).all())
        for row in rows:
            session.expunge(row)
        return rows, total


def count_jobs_by_status() -> dict[str, int]:
    """Job counts grouped by ``status`` — the "jobs by status" summary in
    ``GET /diagnostics``. Deliberately just counts (no title/url/content),
    so it's safe to include verbatim in a report meant to leave the
    machine."""
    with session_scope() as session:
        stmt = select(Job.status, func.count()).group_by(Job.status)
        return {status: int(count) for status, count in session.exec(stmt).all()}


def all_referenced_audio_paths() -> set[str]:
    """Every non-NULL ``Job.audio_path`` currently in the DB.

    Used by ``workers.retention``'s orphaned-audio sweep: a file under
    ``<data_dir>/audio`` that isn't in this set has no row pointing at it and
    is unreachable by any DB-driven delete path (``delete_job`` /
    ``delete_jobs_older_than`` only ever unlink the path the row THEY remove
    points at — a file whose row is already gone, or that never got a row,
    is invisible to both). Cheap — one column scan, no join.
    """
    with session_scope() as session:
        stmt = select(Job.audio_path).where(Job.audio_path.is_not(None))  # type: ignore[union-attr]
        return {path for path in session.exec(stmt).all() if path}


def find_pending_for_restart() -> list[Job]:
    """Return all jobs left in ``queued`` or ``running`` state.

    Used by the worker on startup to re-enqueue work that was in flight when
    the daemon was previously stopped.
    """
    with session_scope() as session:
        stmt = select(Job).where(Job.status.in_(["queued", "running"]))  # type: ignore[attr-defined]
        rows = list(session.exec(stmt).all())
        for row in rows:
            session.expunge(row)
        return rows


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


def delete_job(job_id: str) -> bool:
    """Delete the Job row. FTS triggers and Message FK cascade handle cleanup.

    Also unlinks any cached audio file (``job.audio_path``) and any video
    frames fetched for this job, so we don't leave orphaned multi-MB files on
    disk after the row is gone.

    Emits ``job_event("deleted", {"id": …})``. Returns True if a row was
    deleted, False if the id was not found.
    """
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            return False
        cached_audio = job.audio_path
        _delete_view_state_rows(session, job_id)
        session.delete(job)
    if cached_audio:
        _remove_cached_audio(cached_audio, job_id)
    _delete_job_frames(job_id)
    _emit_deleted(job_id)
    return True


def _delete_job_frames(job_id: str) -> None:
    """Best-effort removal of a job's fetched video frames.

    Imported locally: ``workers`` is a higher layer than ``storage``, and a
    module-level import here would invert that. Frames are optional and their
    absence is the common case, so a failure must never block deleting a row.
    """
    try:
        from src.workers.frames import delete_job_frames

        delete_job_frames(job_id)
    except Exception:
        log.warning("repo: failed to delete frames for job %s", job_id)


def _remove_cached_audio(audio_path: str, job_id: str) -> None:
    """Remove a deleted job's cached audio.

    Current downloads live in a per-job ``audio/job-<id>/`` directory
    (see ``workers.runner._job_audio_dir``) — the whole directory goes.
    Legacy rows point at a flat ``audio/<yt-dlp id>.<ext>`` file whose name
    could be shared with another job (generic media ids are URL basenames),
    so that file is only unlinked when no remaining row references it.
    """
    path = Path(audio_path)
    if path.parent.name == f"job-{job_id}":
        shutil.rmtree(path.parent, ignore_errors=True)
        return
    if audio_path in all_referenced_audio_paths():
        log.info("repo: keeping shared legacy audio %s (still referenced)", audio_path)
        return
    _safe_unlink(path)


def _safe_unlink(path: Path) -> None:
    """Best-effort file removal; warns and continues on OSError."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        log.warning("repo: failed to unlink cached file %s", path)


# ---------------------------------------------------------------------------
# Messages (chat history)
# ---------------------------------------------------------------------------


def add_message(
    job_id: str,
    *,
    role: str,
    content: str,
    frame_refs: list[dict[str, Any]] | None = None,
) -> Message:
    """Insert a chat message for ``job_id`` and return it (detached).

    ``frame_refs`` is the LOOK step's list of ``FrameRef``-shaped dicts
    (``api.schemas.FrameRef.model_dump()``-compatible) — pre-serialised
    here to JSON on ``Message.frame_refs_json`` so the storage layer stays
    Pydantic-free, matching how ``alt_media_candidates_json`` is handled on
    ``Job``. ``None`` or empty is stored as NULL; the API layer treats a
    missing/malformed value as "no frames" (see ``api/jobs.py._to_message``).
    """
    if role not in ("user", "assistant"):
        raise ValueError(f"invalid role: {role!r}")
    frame_refs_json: str | None = None
    if frame_refs:
        frame_refs_json = json.dumps(frame_refs, ensure_ascii=False, separators=(",", ":"))
    msg = Message(
        job_id=job_id,
        role=role,
        content=content,
        created_at=utcnow(),
        frame_refs_json=frame_refs_json,
    )
    with session_scope() as session:
        if session.get(Job, job_id) is None:
            raise KeyError(f"Job {job_id} not found")
        session.add(msg)
        session.flush()
        session.refresh(msg)
        session.expunge(msg)
    return msg


def list_messages(job_id: str) -> list[Message]:
    """Return all messages for ``job_id`` ordered by created_at ascending."""
    with session_scope() as session:
        stmt = (
            select(Message)
            .where(Message.job_id == job_id)
            .order_by(Message.created_at.asc(), Message.id.asc())  # type: ignore[union-attr,attr-defined]
        )
        rows = list(session.exec(stmt).all())
        for row in rows:
            session.expunge(row)
        return rows


# ---------------------------------------------------------------------------
# Side-panel view state (migration v14)
#
# Written by the side panel to restore where the reader left an item. These
# helpers deliberately never touch ``Job.updated_at`` (the Library sorts by
# it) and never publish a job_event: two side panels in two windows must not
# live-react to each other's scrolling, and the Library has nothing to show.
# ---------------------------------------------------------------------------

VIEW_STATE_FIELDS: tuple[str, ...] = (
    "active_tab",
    "summary_scroll",
    "transcript_scroll",
    "playback_seconds",
)


def _delete_view_state_rows(session: Any, job_id: str) -> None:  # noqa: ANN401
    """Drop a job's view state and every page that remembers it.

    Explicit (FK ``ON DELETE CASCADE`` covers it too) so deletion does not
    depend on the foreign_keys pragma — same reasoning as Message rows.
    """
    session.exec(
        JobViewState.__table__.delete().where(JobViewState.job_id == job_id)  # type: ignore[attr-defined]
    )
    session.exec(
        PageViewState.__table__.delete().where(PageViewState.job_id == job_id)  # type: ignore[attr-defined]
    )


def _load_anchor(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _view_state_dict(row: JobViewState) -> dict[str, Any]:
    return {
        "active_tab": row.active_tab,
        "summary_scroll": _load_anchor(row.summary_scroll_json),
        "transcript_scroll": _load_anchor(row.transcript_scroll_json),
        "playback_seconds": row.playback_seconds,
        "updated_at": row.updated_at,
    }


def get_view_state(job_id: str) -> dict[str, Any] | None:
    """The job's saved view state, or None when nothing was saved yet."""
    with session_scope() as session:
        row = session.get(JobViewState, job_id)
        return _view_state_dict(row) if row is not None else None


def update_view_state(job_id: str, changes: dict[str, Any]) -> dict[str, Any] | None:
    """Merge ``changes`` into the job's view state; return the result.

    Only keys present in ``changes`` are written (an explicit ``None``
    clears that field); absent keys keep their stored value. Returns None
    when the job does not exist. Unknown keys raise ValueError.
    """
    unknown = set(changes) - set(VIEW_STATE_FIELDS)
    if unknown:
        raise ValueError(f"unknown view-state fields: {sorted(unknown)}")
    with session_scope() as session:
        if session.get(Job, job_id) is None:
            return None
        row = session.get(JobViewState, job_id)
        if row is None:
            row = JobViewState(job_id=job_id)
            session.add(row)
        if "active_tab" in changes:
            row.active_tab = changes["active_tab"]
        for key in ("summary_scroll", "transcript_scroll"):
            if key in changes:
                value = changes[key]
                setattr(
                    row,
                    f"{key}_json",
                    json.dumps(value, separators=(",", ":")) if value is not None else None,
                )
        if "playback_seconds" in changes:
            row.playback_seconds = changes["playback_seconds"]
        row.updated_at = utcnow()
        session.flush()
        return _view_state_dict(row)


def get_page_view_state(page_url: str) -> str | None:
    """Job id last shown in the side panel for ``page_url`` (None = default)."""
    with session_scope() as session:
        row = session.get(PageViewState, page_url)
        return row.job_id if row is not None else None


def set_page_view_state(page_url: str, job_id: str | None) -> bool:
    """Remember (or with ``job_id=None`` forget) the job shown for a page.

    Returns False when ``job_id`` names a job that does not exist.
    """
    with session_scope() as session:
        row = session.get(PageViewState, page_url)
        if job_id is None:
            if row is not None:
                session.delete(row)
            return True
        if session.get(Job, job_id) is None:
            return False
        if row is None:
            session.add(PageViewState(page_url=page_url, job_id=job_id, updated_at=utcnow()))
        else:
            row.job_id = job_id
            row.updated_at = utcnow()
        return True


# ---------------------------------------------------------------------------
# Retention
# ---------------------------------------------------------------------------


def delete_jobs_older_than(cutoff: datetime) -> int:
    """Delete jobs whose ``added_at`` — when the row appeared ON THIS
    MACHINE, not when the material was processed — is strictly before
    ``cutoff``.

    Deliberately NOT ``created_at``: an imported bundle (see
    ``storage.bundle``) preserves the exporting machine's ``created_at``,
    so sweeping on that column could delete a freshly imported archive of
    old material on its very next pass. ``added_at`` answers "how long has
    this been sitting on THIS machine", which is what retention is actually
    supposed to measure. ``created_at`` keeps its own meaning untouched —
    it's still what the Library shows and sorts by.

    Returns the number of jobs deleted. Message rows are removed by FK
    cascade (foreign_keys pragma is ON). Emits one ``job_event("deleted", …)``
    per row so any open Library updates immediately.

    Unlinks each job's cached audio and fetched frames, same as
    ``delete_job``. This path used to drop the rows only, which left orphaned
    multi-MB audio files behind on every retention sweep.
    """
    cached_audio: list[tuple[str, str]] = []
    with session_scope() as session:
        stmt = select(Job.id).where(Job.added_at < cutoff)
        ids = list(session.exec(stmt).all())
        if not ids:
            return 0
        # Delete via ORM so cascades fire reliably.
        for job_id in ids:
            job = session.get(Job, job_id)
            if job is not None:
                if job.audio_path:
                    cached_audio.append((job.audio_path, job_id))
                # Clear linked rows explicitly — keep behaviour stable across
                # SQLite pragma states (matches delete_job).
                session.exec(
                    Message.__table__.delete().where(Message.job_id == job_id)  # type: ignore[attr-defined]
                )
                _delete_view_state_rows(session, job_id)
                session.delete(job)
    for path, owner_id in cached_audio:
        _remove_cached_audio(path, owner_id)
    for job_id in ids:
        _delete_job_frames(job_id)
        _emit_deleted(job_id)
    return len(ids)


__all__ = [
    "add_message",
    "all_referenced_audio_paths",
    "create_job",
    "delete_job",
    "delete_jobs_older_than",
    "find_pending_for_restart",
    "generate_job_id",
    "get_job",
    "get_page_view_state",
    "get_view_state",
    "insert_imported_job",
    "list_done_translations",
    "list_jobs",
    "list_messages",
    "mark_done",
    "mark_failed",
    "reset_for_retry",
    "set_audio",
    "set_extracted",
    "set_page_view_state",
    "update_status",
    "update_view_state",
]
