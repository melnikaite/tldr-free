"""Background transcript translation.

Translates a job's transcript into a target language and stores the
result in ``transcript_translation``. Reused by:

- ``POST /jobs/{id}/transcript/translate {lang}`` — user explicitly
  asked for a translation.
- ``re_enqueue_pending`` on daemon startup — any row left in
  ``status="running"`` gets picked up so the spinner the user saw
  before the restart actually finishes (we have the source text cached,
  nothing external is needed).

Design constraints (from the project plan):

- **Dedup**: a second ``translate`` call while one is already running for
  ``(job_id, language_code)`` is a no-op. We do this with a row-level
  lock — the first POST inserts a ``queued/running`` row; the second
  sees the row, returns the current status.
- **Pause-aware**: between groups (and via ``respect_pause=True`` on
  ``llm_client.stream_complete``) so the global pause flag works the
  same way as it does for summaries.
- **Progress in percent**: derived from how many SOURCE lines have been
  resolved (translated or, on failure, kept verbatim), plus an in-flight
  estimate for whichever group is currently streaming. No partial text
  is leaked (the UI shows only "Translating N%").
- **Never trust the model's line alignment — verify it deterministically
  and repair by narrowing the window.** The transcript is packed into
  groups with ``llm.chunking.pack_lines`` (never tears a line, unlike
  the summary splitter — see that module's docstring for why
  ``split_for_summary`` is wrong for this job). Each group's output is
  checked line-for-line against the input by ``_align_translation``: a
  mismatch bisects the group and retries the halves, down to a single
  line, before giving up and keeping that line in the source language.
  When only some markers are missing, the good lines are kept and only
  the broken regions are redone (salvage). Each group has its own work
  budget, so one hard group can't starve the rest.
- **Retry continues**: ``text`` survives a retry/restart/failure, and a
  rerun translates only the lines still identical to the source when the
  stored text lines up with it marker-for-marker.
  Losing input is structurally impossible — the worst case is a
  ``status="partial"`` row with some lines left untranslated, never a
  chunk silently dropped.

State life-cycle:

    queued ─ (worker picked up) → running ─ (all lines aligned) → done
                                    ├ (some lines fell back)     → partial
                                    └ (exception)                → failed

A ``failed`` or ``partial`` row stays until the user clicks Retry-all (or
deletes the parent job, which CASCADEs). We never auto-retry on failure
to avoid runaway LLM bursts on a buggy prompt.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlmodel import select

from src.llm import client as llm_client
from src.llm.chunking import pack_lines
from src.llm.languages import Language, UnknownLanguageError, normalize_lang
from src.llm.tokens import count_tokens
from src.storage import repo
from src.storage.db import Job, TranscriptTranslation, session_scope, utcnow
from src.workers import timecodes
from src.workers.broker import get_broker, get_event_broker, job_event
from src.workers.control import get_control

log = logging.getLogger(__name__)


# We pack the input transcript LINE-BY-LINE (never splitting a line) to keep
# a single LLM call within the model's context window. This is the packing
# budget, not the per-call max_tokens (see ``_max_tokens_for``).
_TRANSCRIPT_CHUNK_TOKENS = 2000

# Streaming loop guard + post-hoc degeneration check: a run of MORE than
# this many consecutive identical non-empty output lines is treated as a
# model gone into a repetition loop. Deliberately NOT ``llm.degeneration``
# (the Q&A/summary guard): translation output is line-shaped by contract and
# must tolerate the input's own repetition (see below), which that
# shingle-based detector would flag.
#
# This is a FLOOR, not an absolute cap — see ``_degenerate_run_threshold``.
# Real transcripts legitimately repeat a line many times in a row
# (measured live: 28 consecutive ``[05:28] Ja.`` lines from Whisper before
# ``timecodes.collapse_repeated_segments`` runs on a re-imported/legacy
# job), and this module must not assume that cleanup already happened —
# the effective threshold floats up to match whatever repetition the
# INPUT of a given call already contains.
_MAX_REPEATED_LINES = 6

# How many times a mismatching group may be split (bisected, or salvaged
# into smaller broken regions) before we give up and fall back the
# remaining (sub-)group to source text. Bounds recursion depth.
#
# Must be deep enough to actually REACH single-line granularity on a real
# group, or the single-line retry path (where the code is designed to
# bottom out) is dead code. ``pack_lines`` can produce big groups — measured
# live on a 656-line transcript: 4 groups of 145-177 lines — and at depth 4
# a ~170-line group only narrowed to ~11 lines (170 → 85 → 42 → 21 → 11),
# i.e. an 11-line fallback block where one bad line should have cost 1.
# At depth 8 a ~200-line group bottoms out at ~1 line.
_MAX_BISECT_DEPTH = 8

# Per-GROUP work budget (see ``_GroupBudget``). Measured in work, not
# calls: redoing one salvaged line is far cheaper than redoing 27, so a
# call costs the source tokens of its lines plus a fixed prompt overhead
# (the instructions around the transcript). Each top-level group may spend
# ``_GROUP_BUDGET_FACTOR`` × the cost of its own first call — so one hard
# group can never starve the groups after it (the old per-JOB call budget
# did exactly that: a 117-line job burned all its calls bisecting the
# first groups and copied the last 45 lines verbatim untried), and total
# work for a model that fails every call stays bounded at
# ``_GROUP_BUDGET_FACTOR`` × the work of one clean pass.
_CALL_OVERHEAD_TOKENS = 300
_GROUP_BUDGET_FACTOR = 5

# Salvage heuristics (see ``_broken_regions``). A model that merges the
# next line's text into the current one skips a marker; the line before
# the missing one is always redone (it swallowed the missing text). Lines
# directly next to a broken region are also redone when their
# translated/source length ratio is way off the group's typical ratio —
# a too-long line probably swallowed text, a too-short one lost it. Real
# example around one break: ratios 1.81, 0.2, MISSING, 0.79 with a median
# of 0.85 — all three lines before the gap were wrong. Short lines
# (numbers, "OK", names) have meaningless ratios, so they're ignored.
_SALVAGE_RATIO_LOW = 0.5
_SALVAGE_RATIO_HIGH = 1.7
_SALVAGE_MIN_SOURCE_CHARS = 40

# Runaway single line: a model stuck repeating a word on ONE line never
# emits a newline, so the per-line loop guard can't fire (measured live:
# "Was, was der, was" → "что, что, что, ..." until 3000 max_tokens, ~90 s
# wasted). The stream is cut once the unfinished output line exceeds
# max(_RUNAWAY_STREAM_MIN_CHARS, _RUNAWAY_FACTOR × longest source line);
# after the call, a matched line longer than
# max(_RUNAWAY_CHECK_MIN_CHARS, _RUNAWAY_FACTOR × its own source text)
# is treated like a missing one and redone via salvage.
_RUNAWAY_FACTOR = 4
_RUNAWAY_STREAM_MIN_CHARS = 400
_RUNAWAY_CHECK_MIN_CHARS = 200

# Mid-sentence line breaks are marked with "…" before sending (see
# ``_annotate_breaks``): a line whose text doesn't end a sentence gets a
# trailing " …", and the next line in the same call a leading "… ". This
# stops the model from merging the next line's text into the current one
# (measured: 4 merged lines of 12 → 0; 3 missing of 40 → 0). The added
# ellipses are stripped from the output again before verification.
_SENTENCE_END_CHARS = frozenset(".!?…。！？｡؟۔।॥")
_CLOSING_CHARS = "\"'»”’)]}」』）】〉》"
_ELLIPSIS = "…"
_TRAILING_ELLIPSIS_RE = re.compile(r"\s*(?:…|\.\.\.)(?=[\"'»”’)\]}」』）】〉》]*\s*$)")
_LEADING_ELLIPSIS_RE = re.compile(r"^(\s*)(?:…|\.\.\.)\s*")

# A group is "markerless" (raw_text fallback source: PDF/HTML, legacy jobs)
# when fewer than this fraction of its input lines carry a leading
# ``[MM:SS]``/``[HH:MM:SS]`` marker. Marker-based verification is
# impossible there, so alignment degrades to an emptiness/degeneration
# check only (see ``_align_translation``).
_MARKERLESS_MARKER_FRACTION = 0.9

# Leading ``[MM:SS]`` / ``[HH:MM:SS]`` marker, captured with the rest of the
# line so we can rebuild the line from the INPUT's marker (never trust the
# model's copy of it) plus the OUTPUT's translated text.
_LEADING_MARKER_RE = re.compile(r"^(\[\d{1,2}:\d{2}(?::\d{2})?\])(.*)$")


# In-flight task tracking. The translation coroutine is held in a
# module-level set so Python's GC doesn't kill it before completion
# (same trick the API uses for the main pipeline tasks).
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def enqueue_translation(job_id: str, lang_input: str) -> dict[str, Any]:
    """Ensure a translation task for ``(job_id, lang_input)`` is running.

    Dedup contract:
      - If a row already exists with status ``running`` / ``queued`` /
        ``done`` / ``partial`` for this ``(job_id, language_code)`` —
        return its current status, don't spawn a new task. ``partial`` is
        treated like ``done`` here: it already has usable text, so
        selecting the language again must not silently restart the work.
      - If a row exists with status ``failed`` — clear the error, reset
        status to ``queued``, spawn the task. Manual retry path; any
        stored ``text`` is kept so the worker can continue from it (see
        ``_run``).
      - No row → insert ``queued``, spawn the task.

    Works even when the source transcript isn't ready yet (job still in
    extraction phase). The spawned worker polls for the source text and
    starts translating as soon as it appears. UI sees an immediate chip
    with a spinner — no error.

    Raises ``KeyError`` if the parent job is missing, ``UnknownLanguageError``
    if ``lang_input`` doesn't normalise to a supported code.
    """
    lang = normalize_lang(lang_input)
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(f"job {job_id} not found")
        # en→en (or other matching source) — return the original directly
        # rather than spinning Gemma for an identity translation. Only
        # short-circuit when the source language IS known; if it's null
        # (PDF / HTML / pre-extraction), let the worker run — Gemma will
        # detect and translate.
        source_lang = getattr(job, "transcript_language", None)
        if source_lang and source_lang == lang.code:
            return {
                "language_code": lang.code,
                "status": "done",
                "progress_percent": 100,
                "is_source": True,
            }

        existing = session.get(TranscriptTranslation, (job_id, lang.code))
        if existing is not None:
            if existing.status in ("queued", "running", "done", "partial"):
                return _row_summary(existing)
            # failed — reset and re-spawn. ``text`` is kept: the worker
            # continues from it when it still lines up with the source.
            existing.status = "queued"
            existing.progress_percent = 0
            existing.error = None
            existing.updated_at = utcnow()
            session.add(existing)
        else:
            row = TranscriptTranslation(
                job_id=job_id,
                language_code=lang.code,
                status="queued",
                progress_percent=0,
            )
            session.add(row)

    _spawn(job_id, lang)
    _publish_translation_event(job_id, lang.code, "queued", 0, None)
    return {
        "language_code": lang.code,
        "status": "queued",
        "progress_percent": 0,
        "is_source": False,
    }


def _reset_failed_rows(job_id: str) -> list[dict[str, Any]]:
    """DB-only: flip every ``failed``/``partial`` translation row for
    ``job_id`` back to ``queued`` (clearing error / progress). ``text`` is
    KEPT: ``_run`` continues from it, translating only the lines still
    identical to the source.
    Returns the row summaries so the async caller can spawn workers for
    each.

    Raises ``KeyError`` when the parent job doesn't exist.
    """
    out: list[dict[str, Any]] = []
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(f"job {job_id} not found")
        rows = session.exec(
            select(TranscriptTranslation).where(
                TranscriptTranslation.job_id == job_id,
                TranscriptTranslation.status.in_(("failed", "partial")),  # type: ignore[attr-defined]
            )
        ).all()
        for row in rows:
            row.status = "queued"
            row.progress_percent = 0
            row.error = None
            row.updated_at = utcnow()
            session.add(row)
            out.append(_row_summary(row))
    return out


async def retry_all_failed(job_id: str) -> list[dict[str, Any]]:
    """Re-enqueue every ``failed`` OR ``partial`` translation row for
    ``job_id`` — a partial row has SOME lines still in the source
    language, so it's as much a "retry me" candidate as a fully failed
    one; the existing "Retry all" button covers both.

    Async because ``_spawn`` calls ``asyncio.create_task`` which requires
    a running event loop. Callers (the API endpoint, tests) must be in
    an async context — sync FastAPI route handlers run on the threadpool
    where create_task would raise ``RuntimeError``.

    Returns the list of summaries that were re-enqueued (each as a dict
    matching ``TranscriptTranslationSummary``). Idempotent: rows in any
    other status are left alone.
    """
    out = _reset_failed_rows(job_id)
    # Spawn coroutines outside the session scope so the worker sees the
    # committed row state.
    for row_summary in out:
        try:
            lang = normalize_lang(row_summary["language_code"])
            _spawn(job_id, lang)
            _publish_translation_event(
                job_id, lang.code, "queued", 0, None,
            )
        except UnknownLanguageError:
            # Stored language is no longer in our supported list — leave
            # the row queued but the worker will fail when it tries to
            # normalise. Edge case (we removed a language).
            log.warning(
                "translator: cannot retry job %s lang %s — unknown",
                job_id, row_summary["language_code"],
            )
    return out


def re_enqueue_running_on_startup() -> int:
    """Pick up translation rows still in ``running`` after a daemon restart.

    Called from ``main.lifespan`` so spinners the user saw before the
    restart actually finish. Resets ``progress_percent`` to 0; the worker
    continues from the text checkpointed after each finished group (or
    kept from a previous attempt), so only unfinished lines are redone.

    Returns the count of rows re-enqueued.
    """
    count = 0
    with session_scope() as session:
        rows = session.exec(
            select(TranscriptTranslation).where(
                TranscriptTranslation.status.in_(("running", "queued"))  # type: ignore[attr-defined]
            )
        ).all()
        for row in rows:
            row.status = "queued"
            row.progress_percent = 0
            row.updated_at = utcnow()
            session.add(row)
            count += 1

    if count == 0:
        return 0

    # Spawn after commit so the workers see the new row state.
    with session_scope() as session:
        rows = session.exec(
            select(TranscriptTranslation).where(
                TranscriptTranslation.status == "queued"
            )
        ).all()
        targets = [(r.job_id, r.language_code) for r in rows]

    for job_id, code in targets:
        try:
            lang = normalize_lang(code)
        except UnknownLanguageError:
            log.warning(
                "translator: startup re-enqueue skipped job %s lang %s — unsupported",
                job_id, code,
            )
            continue
        _spawn(job_id, lang)
    log.info("translator: re-enqueued %d translation task(s) at startup", count)
    return count


# ---------------------------------------------------------------------------
# Internals — per-group work budget
# ---------------------------------------------------------------------------


def _call_cost(lines: list[str]) -> int:
    """Work units one LLM call on ``lines`` costs: source tokens plus a
    fixed prompt overhead (see ``_CALL_OVERHEAD_TOKENS``)."""
    return count_tokens("\n".join(lines)) + _CALL_OVERHEAD_TOKENS


class _GroupBudget:
    """Work ceiling for ONE top-level group and every retry, salvage and
    bisection call made on its behalf.

    The first call is always allowed. Once the budget is spent, every
    further ``_translate_group`` call falls back to source text
    immediately instead of making another call. ``calls`` counts the calls
    actually made (for the end-of-job summary log); ``job_id`` is only
    used for log lines.
    """

    __slots__ = ("calls", "exhausted", "job_id", "limit", "used")

    def __init__(self, limit: int, *, job_id: str = "") -> None:
        self.limit = limit
        self.used = 0
        self.calls = 0
        self.exhausted = False
        self.job_id = job_id

    @classmethod
    def for_group(cls, lines: list[str], *, job_id: str = "") -> _GroupBudget:
        return cls(_GROUP_BUDGET_FACTOR * _call_cost(lines), job_id=job_id)

    def try_consume(self, cost: int) -> bool:
        if self.calls > 0 and self.used + cost > self.limit:
            return False
        self.used += cost
        self.calls += 1
        return True


# ---------------------------------------------------------------------------
# Internals — marker-based alignment
# ---------------------------------------------------------------------------


def _extract_marker(line: str) -> tuple[str, str] | None:
    """Split a line into ``(marker, rest)`` or ``None`` if it has no
    leading ``[MM:SS]``/``[HH:MM:SS]`` marker."""
    m = _LEADING_MARKER_RE.match(line)
    if not m:
        return None
    return m.group(1), m.group(2)


def _marker_seconds(marker: str) -> int:
    """Parse a ``[MM:SS]``/``[HH:MM:SS]`` marker into total seconds.

    Matching markers by parsed VALUE rather than raw string means a model
    that copies the marker with a cosmetic slip — dropping the leading
    zero (``[1:02]`` for ``[01:02]``), say — still counts as the same
    marker for alignment purposes. The reconstructed line always uses the
    INPUT's own marker text regardless (see ``_align_translation``), so
    this tolerance never lets a mangled marker leak into stored output.
    """
    parts = [int(p) for p in marker.strip("[]").split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts[-3], parts[-2], parts[-1]
    return h * 3600 + m * 60 + s


def _longest_repeat_run(lines: list[str]) -> int:
    """Length of the longest run of CONSECUTIVE identical non-empty lines.

    Shared by both degeneration checks below. A blank line breaks a run
    (it can't be "the same text repeated" across a gap).
    """
    longest = 0
    run = 0
    prev: str | None = None
    for line in lines:
        stripped = line.strip()
        if not stripped:
            run = 0
            prev = None
            continue
        run = run + 1 if stripped == prev else 1
        longest = max(longest, run)
        prev = stripped
    return longest


def _degenerate_run_threshold(input_lines: list[str]) -> int:
    """The repeat-run length beyond which OUTPUT is treated as a runaway
    loop, for a call whose input is ``input_lines``.

    Deliberately NOT a fixed constant: some real transcripts legitimately
    repeat a line many times in a row (measured on a live job: 28
    consecutive ``[05:28] Ja.`` lines from Whisper) — collapsing those is
    ``timecodes.collapse_repeated_segments``'s job upstream, not this
    module's, and the translator must not assume that pass has already
    run. A faithful translation of a genuinely-repetitive INPUT is
    exactly as repetitive, so the threshold floats up to match whatever
    repetition the input itself already contains; only a run that goes
    BEYOND what the input justifies is flagged.
    """
    return max(_MAX_REPEATED_LINES, _longest_repeat_run(input_lines))


def _has_degenerate_run(lines: list[str], threshold: int) -> bool:
    """True if ``lines`` contains a run of more than ``threshold``
    CONSECUTIVE identical non-empty lines — a post-hoc catch for a
    repetition loop the streaming guard (``_stream_group``) missed,
    e.g. because the whole loop arrived in one delta."""
    return _longest_repeat_run(lines) > threshold


# Below this many lines, a group matching the source is normal rather than
# suspicious: after bisection has narrowed down to a single line, that line
# legitimately matching the original (a number, a proper noun, "OK",
# "2024") happens all the time and is not evidence of an echo. See
# ``_group_is_echo``.
_ECHO_MIN_GROUP_SIZE = 2


def _group_is_echo(
    source_texts: list[str],
    translated_texts: list[str],
    *,
    source_lang: str | None,
    target_lang: str,
) -> bool:
    """True when an ENTIRE group's translated text is byte-identical
    (modulo surrounding whitespace) to the source — the signature of a
    model that copied its input instead of translating it (measured live:
    qwen3-1.7b returned 139/139 lines identical to an English source
    translated to Russian; our structural-only check accepted it).

    Deliberately a GROUP-level check, not per-line: a single line
    legitimately matching the source is unremarkable (numbers, proper
    nouns, "OK", "2024") and happens constantly, but the model echoing the
    WHOLE group is not — that's rule 1 of the design. Two guards keep this
    from misfiring:

    - Groups of size < ``_ECHO_MIN_GROUP_SIZE`` are never flagged. Once
      bisection has narrowed a mismatch down to one line, that line
      matching the original is the NORMAL case, not an echo — flagging it
      would roll back correctly-translated short lines forever (bisection
      would never converge).
    - Skipped outright when ``source_lang`` is known and equals
      ``target_lang`` — a same-language "translation" is SUPPOSED to come
      back identical (though in practice ``enqueue_translation`` already
      short-circuits that case before any LLM call happens). If
      ``source_lang`` is unavailable (``None``), we do not guess via
      alphabet heuristics — the check runs, on the theory that an unknown
      source is more likely a detection gap than a same-language request.

    ``source_texts``/``translated_texts`` must already be the comparable
    per-line units — the text AFTER the ``[MM:SS]`` marker for
    marker-bearing input (the marker is contractually required to match;
    it isn't evidence either way), or the whole line for markerless input.
    Compared with ``.strip()`` so trivial whitespace differences don't mask
    an echo.
    """
    if source_lang is not None and source_lang == target_lang:
        return False
    if len(source_texts) < _ECHO_MIN_GROUP_SIZE:
        return False
    if len(source_texts) != len(translated_texts):
        return False
    return all(
        s.strip() == t.strip()
        for s, t in zip(source_texts, translated_texts, strict=True)
    )


@dataclass
class _Check:
    """Outcome of verifying one call's output against its input.

    ``aligned`` is the rebuilt output on success, ``None`` on failure.
    On failure ``reason`` says why (for logs). ``kept``/``regions`` are set
    only when the failure is salvageable (some markers missing, the rest
    look fine): ``kept[i]`` is the rebuilt line for input ``i`` (``None``
    where missing) and ``regions`` are half-open ``(start, end)`` spans
    that must be redone — everything outside them is good as-is.
    """

    aligned: list[str] | None
    reason: str = ""
    kept: list[str | None] | None = None
    regions: list[tuple[int, int]] | None = None


def _match_markers(
    parsed_in: list[tuple[str, str]], output_lines: list[str],
) -> list[str | None]:
    """Per input line, the matched output text (after the marker, with any
    following unmarked output lines absorbed), or ``None`` if its marker
    can't be found.

    Forward-only cursor: each input marker matches the first not-yet-
    consumed output line carrying the same marker BY VALUE, so duplicate
    markers align in encounter order. A missing marker does NOT advance
    the cursor — the next input line searches from the same place.
    """
    parsed_out = [_extract_marker(line) for line in output_lines]
    n_out = len(output_lines)
    cursor = 0
    matched: list[str | None] = []
    for marker, _input_rest in parsed_in:
        marker_secs = _marker_seconds(marker)
        match_idx = None
        matched_rest = ""
        for j in range(cursor, n_out):
            out_parsed = parsed_out[j]
            if out_parsed is not None and _marker_seconds(out_parsed[0]) == marker_secs:
                match_idx = j
                matched_rest = out_parsed[1]
                break
        if match_idx is None:
            matched.append(None)
            continue

        text = matched_rest
        k = match_idx + 1
        absorbed: list[str] = []
        while k < n_out and parsed_out[k] is None:
            stripped = output_lines[k].strip()
            if stripped:
                absorbed.append(stripped)
            k += 1
        if absorbed:
            text = text.rstrip() + " " + " ".join(absorbed)
        matched.append(text)
        cursor = k
    return matched


def _broken_regions(
    source_rests: list[str],
    matched: list[str | None],
    runaway: frozenset[int] = frozenset(),
) -> list[tuple[int, int]]:
    """Half-open spans of input lines to redo after a partial match.

    A region is a run of missing lines plus the matched line right before
    it (that line swallowed the missing text — keeping it would duplicate
    content), then grown over directly adjacent matched lines, in both
    directions, while their length ratio looks wrong (see the
    ``_SALVAGE_*`` constants). Overlapping/touching regions merge.

    ``runaway`` lines (see ``_is_runaway``) are passed as missing in
    ``matched`` but swallowed nothing from their predecessor, so the line
    before them is only redone if its own ratio looks wrong.
    """
    n = len(matched)
    ratios: dict[int, float] = {}
    for i, (src, out) in enumerate(zip(source_rests, matched, strict=True)):
        src_len = len(src.strip())
        if out is not None and src_len >= _SALVAGE_MIN_SOURCE_CHARS:
            ratios[i] = len(out.strip()) / src_len
    median = statistics.median(ratios.values()) if ratios else 0.0

    def suspicious(i: int) -> bool:
        if median <= 0 or i not in ratios:
            return False
        r = ratios[i]
        return not (_SALVAGE_RATIO_LOW * median <= r <= _SALVAGE_RATIO_HIGH * median)

    redo = [False] * n
    for i in range(n):
        if matched[i] is None:
            redo[i] = True
            if i > 0 and i not in runaway:
                redo[i - 1] = True

    def runs() -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        i = 0
        while i < n:
            if redo[i]:
                j = i
                while j < n and redo[j]:
                    j += 1
                out.append((i, j))
                i = j
            else:
                i += 1
        return out

    for s, e in runs():
        while s > 0 and not redo[s - 1] and suspicious(s - 1):
            s -= 1
            redo[s] = True
        while e < n and not redo[e] and suspicious(e):
            redo[e] = True
            e += 1
    return runs()


def _is_runaway(source_rest: str, translated: str) -> bool:
    """A translated line far longer than its source — a model stuck
    repeating a word on ONE line (measured live: a German stutter turned
    into "что, что, что, ..." until max_tokens). See
    ``_RUNAWAY_CHECK_*``."""
    limit = max(_RUNAWAY_CHECK_MIN_CHARS, _RUNAWAY_FACTOR * len(source_rest.strip()))
    return len(translated.strip()) > limit


def _check_translation(
    input_lines: list[str],
    output_lines: list[str],
    *,
    source_lang: str | None = None,
    target_lang: str = "",
) -> _Check:
    """Full verification behind ``_align_translation``, plus a salvage
    plan when the only problem is missing (or runaway) lines. See
    ``_align_translation`` for the pass/fail rules. An output from an
    aborted stream (``_StreamOutput.runaway``) on markerless input fails
    as a "runaway line"; on marked input the overlong line itself is
    caught per line."""
    if _has_degenerate_run(output_lines, _degenerate_run_threshold(input_lines)):
        return _Check(None, "repetition loop")

    if not input_lines:
        return _Check([])

    parsed_in = [_extract_marker(line) for line in input_lines]
    marker_count = sum(1 for p in parsed_in if p is not None)
    if marker_count / len(input_lines) < _MARKERLESS_MARKER_FRACTION:
        joined = "\n".join(output_lines).strip()
        if not joined:
            return _Check(None, "empty output")
        if getattr(output_lines, "runaway", False):
            return _Check(None, "runaway line")
        if _group_is_echo(
            input_lines, output_lines, source_lang=source_lang, target_lang=target_lang,
        ):
            return _Check(None, "echo of the source")
        return _Check(list(output_lines))

    if marker_count != len(input_lines):
        # Predominantly marked, but at least one line in THIS particular
        # window has no marker of its own — verification would silently
        # skip it. Shouldn't happen given how marked transcripts are
        # built, but fail closed rather than guess.
        return _Check(None, "unmarked input line")

    if not "\n".join(output_lines).strip():
        return _Check(None, "empty output")

    parsed = [p for p in parsed_in if p is not None]
    source_rests = [rest for _m, rest in parsed]
    matched = _match_markers(parsed, output_lines)
    runaway = frozenset(
        i for i, m in enumerate(matched)
        if m is not None and _is_runaway(source_rests[i], m)
    )
    for i in runaway:
        matched[i] = None
    missing = [i for i, m in enumerate(matched) if m is None and i not in runaway]

    if not missing and not runaway:
        texts = [m or "" for m in matched]
        if _group_is_echo(
            source_rests, texts, source_lang=source_lang, target_lang=target_lang,
        ):
            return _Check(None, "echo of the source")
        return _Check([f"{marker}{t}" for (marker, _r), t in zip(parsed, texts, strict=True)])

    def _markers(idx: list[int]) -> str:
        shown = ", ".join(parsed[i][0] for i in idx[:10])
        return shown + (", ..." if len(idx) > 10 else "")

    parts = []
    if missing:
        parts.append(f"missing {len(missing)} of {len(input_lines)} markers ({_markers(missing)})")
    if runaway:
        ridx = sorted(runaway)
        parts.append(f"runaway {len(ridx)} of {len(input_lines)} lines ({_markers(ridx)})")
    reason = "; ".join(parts)
    kept_idx = [i for i, m in enumerate(matched) if m is not None]
    if _group_is_echo(
        [source_rests[i] for i in kept_idx],
        [matched[i] or "" for i in kept_idx],
        source_lang=source_lang, target_lang=target_lang,
    ):
        return _Check(None, reason + "; matched lines echo the source")
    kept: list[str | None] = [
        f"{marker}{m}" if m is not None else None
        for (marker, _r), m in zip(parsed, matched, strict=True)
    ]
    return _Check(None, reason, kept, _broken_regions(source_rests, matched, runaway))


def _align_translation(
    input_lines: list[str],
    output_lines: list[str],
    *,
    source_lang: str | None = None,
    target_lang: str = "",
) -> list[str] | None:
    """Verify and rebuild ``output_lines`` against ``input_lines``.

    Returns ``None`` on any of:
    - a degenerate repeated run in the output,
    - (marker-bearing input) an input marker that can't be found, forward
      of the cursor, anywhere in the output, or a matched line that is a
      runaway (far longer than its source, see ``_is_runaway``),
    - (markerless input) an empty output,
    - the group as a whole is an ECHO of the source — see
      ``_group_is_echo``. This is structurally indistinguishable from a
      "perfect" translation (markers match, no repeats) but means
      translation never actually happened; it is treated exactly like any
      other verification failure, i.e. it goes down the same
      retry/bisection/fallback path, never a new status.

    ``_check_translation`` holds the logic; this wrapper only exposes
    the pass/fail result (``runtime_check`` uses it as-is).

    On success for marker-bearing input, returns EXACTLY
    ``len(input_lines)`` lines, each rebuilt as the INPUT's own marker
    (never the model's copy of it) followed by the matched output line's
    text, with any unmarked output lines that immediately follow it
    (up to the next marked line) absorbed into that text — this is what
    lets a model that split one input line into two still align cleanly.

    Markerless input (the ``raw_text`` fallback source for PDF/HTML/legacy
    jobs — no ``[MM:SS]`` markers to verify against) has no way to check
    line-for-line correctness, so we accept the output as-is once it's
    non-empty, free of a degenerate run, and not a whole-group echo; the
    returned list is whatever the model produced, not necessarily
    ``len(input_lines)`` long.

    The degeneration threshold is relative to THIS input (see
    ``_degenerate_run_threshold``) — a faithful translation of a
    genuinely-repetitive source (real Whisper transcripts can legitimately
    repeat one line dozens of times) must not be rejected just because it
    repeats too.

    ``source_lang``/``target_lang`` feed the echo check's same-language
    exception (see ``_group_is_echo``) — pass the job's own
    ``transcript_language`` explicitly rather than defaulting and letting
    the check silently skip that exception.
    """
    return _check_translation(
        input_lines, output_lines, source_lang=source_lang, target_lang=target_lang,
    ).aligned


# ---------------------------------------------------------------------------
# Internals — LLM call + streaming loop guard
# ---------------------------------------------------------------------------


def _max_tokens_for(text: str) -> int:
    """Dynamic ``max_tokens`` for one translation call.

    Fixed 4000 was measured thin: Russian output runs ~1.5x the source
    token count, so a 2000-token source chunk can legitimately need ~3000
    tokens of RU output alone, before counting any repair/bisection
    overhead. ``count_tokens(text) * 2.5`` gives generous headroom;
    floor/ceiling keep tiny and huge groups sane.
    """
    return max(512, min(8000, int(count_tokens(text) * 2.5)))


class _StreamOutput(list[str]):
    """Raw output lines of one call; ``runaway`` is True when the stream
    was cut because a single line ran away (see ``_RUNAWAY_*``)."""

    runaway: bool = False


def _ends_sentence(text: str) -> bool:
    stripped = text.rstrip().rstrip(_CLOSING_CHARS).rstrip()
    if stripped.endswith("..."):
        return True
    return bool(stripped) and stripped[-1] in _SENTENCE_END_CHARS


def _annotate_breaks(lines: list[str]) -> tuple[list[str], dict[int, tuple[bool, bool]]]:
    """Mark mid-sentence breaks for the model (see ``_SENTENCE_END_CHARS``).

    Returns the annotated lines and, per marker VALUE (seconds), which
    ellipses were ADDED: ``(leading, trailing)``. Only added ones are
    stripped from the output later (``_strip_breaks``); an ellipsis the
    source already had stays.
    """
    out: list[str] = []
    added: dict[int, tuple[bool, bool]] = {}
    prev_open = False
    for line in lines:
        parsed = _extract_marker(line)
        if parsed is None:
            out.append(line)
            prev_open = False
            continue
        marker, rest = parsed
        body = rest.strip()
        if not body:
            out.append(line)
            prev_open = False
            continue
        lead = prev_open and _LEADING_ELLIPSIS_RE.match(body) is None
        trail = not _ends_sentence(body)
        text = body
        if lead:
            text = f"{_ELLIPSIS} {text}"
        if trail:
            text = f"{text} {_ELLIPSIS}"
        out.append(f"{marker} {text}")
        secs = _marker_seconds(marker)
        old = added.get(secs, (False, False))
        added[secs] = (old[0] or lead, old[1] or trail)
        prev_open = trail
    return out, added


def _strip_breaks(output_lines: list[str], added: dict[int, tuple[bool, bool]]) -> list[str]:
    """Remove the ellipses ``_annotate_breaks`` added, matched by marker
    value. A trailing one may sit on the last unmarked continuation line
    of a marked block (those get absorbed into the marked line later)."""
    out = list(output_lines)
    i = 0
    n = len(out)
    while i < n:
        parsed = _extract_marker(out[i])
        if parsed is None:
            i += 1
            continue
        marker, rest = parsed
        lead, trail = added.get(_marker_seconds(marker), (False, False))
        if lead:
            rest = _LEADING_ELLIPSIS_RE.sub(r"\1", rest, count=1)
        j = i + 1
        while j < n and _extract_marker(out[j]) is None:
            j += 1
        last = i
        for k in range(i + 1, j):
            if out[k].strip():
                last = k
        if trail:
            if last == i:
                rest = _TRAILING_ELLIPSIS_RE.sub("", rest, count=1)
            else:
                out[last] = _TRAILING_ELLIPSIS_RE.sub("", out[last], count=1)
                rest = _TRAILING_ELLIPSIS_RE.sub("", rest, count=1)
        out[i] = f"{marker}{rest}"
        i = j
    return out


async def _stream_group(
    lines: list[str],
    lang: Language,
    prompt_template: str,
    *,
    on_delta: Callable[[str], None] | None = None,
) -> _StreamOutput:
    """Stream one LLM call translating ``lines`` (joined with ``\\n``).

    Marked lines are annotated with "…" at mid-sentence breaks first
    (``_annotate_breaks``) and those ellipses are stripped from the output
    again (``_strip_breaks``), so they never reach verification or stored
    text. ``max_tokens`` is based on the original text.

    Two streaming guards stop burning tokens on a runaway model early
    (the post-hoc checks in ``_check_translation`` are the real defence):
    a run of identical lines beyond ``_degenerate_run_threshold(lines)``,
    and a single unfinished line longer than
    max(``_RUNAWAY_STREAM_MIN_CHARS``, ``_RUNAWAY_FACTOR`` × longest
    source line) — the latter sets ``runaway`` on the result.

    Returns the output split on ``\\n`` — NOT yet verified.
    """
    text = "\n".join(lines)
    annotated, added = _annotate_breaks(lines)
    prompt = prompt_template.format(
        target_language_name=lang.english_name,
        transcript="\n".join(annotated),
    )
    max_tokens = _max_tokens_for(text)
    threshold = _degenerate_run_threshold(lines)
    line_limit = max(
        _RUNAWAY_STREAM_MIN_CHARS,
        _RUNAWAY_FACTOR * max((len(line) for line in lines), default=0),
    )

    def _finish(runaway: bool = False) -> _StreamOutput:
        result = _StreamOutput(_strip_breaks("".join(buf).split("\n"), added))
        result.runaway = runaway
        return result

    buf: list[str] = []
    pending_line = ""
    last_line: str | None = None
    repeat_run = 0
    async for delta in llm_client.stream_complete(
        prompt,
        max_tokens=max_tokens,
        temperature=0.2,  # low but non-zero to avoid robotic phrasing
        respect_pause=True,
    ):
        buf.append(delta)
        if on_delta is not None:
            on_delta("".join(buf))
        pending_line += delta
        while "\n" in pending_line:
            line, pending_line = pending_line.split("\n", 1)
            stripped = line.strip()
            if stripped:
                repeat_run = repeat_run + 1 if stripped == last_line else 1
                last_line = stripped
            else:
                repeat_run = 0
                last_line = None
            if repeat_run > threshold:
                # Runaway repetition loop — stop reading now rather than
                # burning the rest of max_tokens on filler.
                return _finish()
        if len(pending_line) > line_limit:
            # One line running away without ever emitting a newline.
            return _finish(runaway=True)
    return _finish()


def _log_rejection(
    budget: _GroupBudget, lang: Language, depth: int, n_lines: int,
    reason: str, next_step: str,
) -> None:
    """One WARNING per rejected call. Never logs transcript text."""
    log.warning(
        "translator: rejected job=%s lang=%s depth=%d lines=%d reason=%s next=%s",
        budget.job_id, lang.code, depth, n_lines, reason, next_step,
    )


def _budget_out(
    budget: _GroupBudget, lang: Language, depth: int, n_lines: int,
) -> None:
    if not budget.exhausted:
        budget.exhausted = True
        log.warning(
            "translator: group budget exhausted job=%s lang=%s depth=%d "
            "used=%d limit=%d calls=%d; remaining spans fall back to source "
            "(first: %d lines)",
            budget.job_id, lang.code, depth, budget.used, budget.limit,
            budget.calls, n_lines,
        )


async def _translate_group(
    lines: list[str],
    lang: Language,
    prompt_template: str,
    *,
    depth: int,
    budget: _GroupBudget | None = None,
    on_delta: Callable[[str], None] | None = None,
    source_lang: str | None = None,
) -> tuple[list[str], int]:
    """Translate ``lines`` (a group from ``pack_lines``, or a sub-span of
    one), verifying alignment and repairing by narrowing the window on
    mismatch.

    Returns ``(output_lines, fallback_count)`` — ``fallback_count`` is how
    many of ``lines`` ended up copied verbatim from the source because no
    amount of retrying produced an aligned translation for them. For
    marker-bearing input the output is always exactly ``len(lines)`` lines,
    in order.

    Order of attempts:
    1. One LLM call on the whole span; aligned → done.
    2. Single line, still mismatched → retry once more; still mismatched
       → fall back that one line to source (counted).
    3. Only some markers missing and the rest look fine → SALVAGE: keep
       the good lines, recurse (depth+1) into each broken region (see
       ``_broken_regions``) separately.
    4. Otherwise (repetition loop, echo, empty output, or the broken
       region is the whole span) → bisect in half, recurse into both.
    5. Depth limit or the group's work budget exhausted → fall back the
       remaining (sub-)span to source, counted.

    ``budget`` is the top-level group's ``_GroupBudget``, shared by every
    recursive call for that group; ``None`` creates one for ``lines``.
    ``source_lang`` (the job's ``transcript_language``, may be ``None``)
    is threaded through unchanged so the echo check's same-language
    exception applies at every depth.
    """
    if not lines:
        return [], 0
    if budget is None:
        budget = _GroupBudget.for_group(lines)

    n = len(lines)
    cost = _call_cost(lines)
    if not budget.try_consume(cost):
        _budget_out(budget, lang, depth, n)
        return list(lines), n

    output_lines = await _stream_group(lines, lang, prompt_template, on_delta=on_delta)
    check = _check_translation(
        lines, output_lines, source_lang=source_lang, target_lang=lang.code,
    )
    if check.aligned is not None:
        return check.aligned, 0

    if n == 1:
        _log_rejection(budget, lang, depth, n, check.reason, "retry")
        if not budget.try_consume(cost):
            _budget_out(budget, lang, depth, n)
            return list(lines), 1
        retry_output = await _stream_group(lines, lang, prompt_template, on_delta=on_delta)
        retry = _check_translation(
            lines, retry_output, source_lang=source_lang, target_lang=lang.code,
        )
        if retry.aligned is not None:
            return retry.aligned, 0
        _log_rejection(budget, lang, depth, n, retry.reason, "fallback")
        return list(lines), 1

    regions = check.regions
    if check.kept is not None and regions and regions != [(0, n)]:
        redo = sum(e - s for s, e in regions)
        at_limit = depth >= _MAX_BISECT_DEPTH
        _log_rejection(
            budget, lang, depth, n, check.reason,
            f"salvage keep={n - redo} redo={redo} in {len(regions)} region(s)"
            + (" as fallback (depth limit)" if at_limit else ""),
        )
        result: list[str] = [k if k is not None else src for k, src in zip(check.kept, lines, strict=True)]
        fallback = 0
        for s, e in regions:
            if at_limit:
                sub, sub_fb = list(lines[s:e]), e - s
            else:
                sub, sub_fb = await _translate_group(
                    lines[s:e], lang, prompt_template, depth=depth + 1,
                    budget=budget, on_delta=on_delta, source_lang=source_lang,
                )
            result[s:e] = sub
            fallback += sub_fb
        return result, fallback

    if depth >= _MAX_BISECT_DEPTH:
        _log_rejection(budget, lang, depth, n, check.reason, "fallback (depth limit)")
        return list(lines), n

    _log_rejection(budget, lang, depth, n, check.reason, "bisect")
    # Progress must not freeze for the whole duration of a bisecting
    # group — that's the SLOWEST case (several LLM calls deep) — so keep
    # reporting through the recursion. A sub-call's fraction is computed
    # against the ORIGINAL group's line count (the closure `_run` built),
    # so it under-reports relative to what's already been published; that
    # is harmless because ``_publish_pct`` only ever moves forward.
    mid = n // 2
    left_out, left_fallback = await _translate_group(
        lines[:mid], lang, prompt_template, depth=depth + 1, budget=budget,
        on_delta=on_delta, source_lang=source_lang,
    )
    right_out, right_fallback = await _translate_group(
        lines[mid:], lang, prompt_template, depth=depth + 1, budget=budget,
        on_delta=on_delta, source_lang=source_lang,
    )
    return left_out + right_out, left_fallback + right_fallback


# ---------------------------------------------------------------------------
# Internals — the worker loop
# ---------------------------------------------------------------------------


def _spawn(job_id: str, lang: Language) -> None:
    """Create the background task. Kept module-level so GC won't kill it."""
    task = asyncio.create_task(
        _run(job_id, lang),
        name=f"translate:{job_id}:{lang.code}",
    )
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)


async def _run(job_id: str, lang: Language) -> None:
    """Translate the transcript into ``lang``, line-group by line-group.

    Source preference: when fine-grained Whisper / YouTube segments are
    available (``Job.raw_segments_json``), we translate THOSE so the
    output keeps the same 1-5 s granularity as the original Transcript
    tab. Falls back to the 30-second-bucketed ``Job.raw_text`` for
    legacy jobs and unpatched-mlx fallbacks where segments weren't
    captured.

    May spend time at the start waiting for the source transcript to be
    extracted — if the user requested a translation BEFORE the pipeline
    had finished Whisper. We poll every 3 s; this is cheap (a single DB
    read) and lets the chip show "running 0%" with a spinner during the
    wait.

    Continues from the row's stored ``text`` when it lines up with the
    source (see ``_reusable_lines``): only lines still identical to the
    source are translated, in contiguous runs. The text is checkpointed
    after every group (marked sources only), so a restart or a failure
    loses at most the group in flight.

    Result status: ``done`` when every source line ended up translated,
    ``partial`` when some lines fell back to source text (see
    ``_translate_group``), ``failed`` only on an outright exception (e.g.
    the backend unreachable) — a model that merely mangles its output no
    longer fails the whole job, it degrades to ``partial``.
    """
    waited = await _wait_for_source_text(job_id, lang.code)
    if waited is None:
        # Job failed during extraction or was deleted; status already
        # recorded by ``_wait_for_source_text``.
        return
    source_text, source_lang = waited

    input_lines = source_text.splitlines()
    total_lines = len(input_lines)
    if total_lines == 0:
        _update_status(
            job_id, lang.code,
            status="failed",
            progress_percent=0,
            error="transcript is empty",
        )
        _publish_translation_event(
            job_id, lang.code, "failed", 0, "transcript is empty",
        )
        return

    # Continue a previous attempt (Retry, or a restart mid-retry) when the
    # stored text still lines up with the source; otherwise start over.
    stored_text = _load_stored_text(job_id, lang.code)
    previous = _reusable_lines(input_lines, stored_text)
    if previous is None:
        if stored_text:
            log.info(
                "translator: job=%s lang=%s stored text does not match the "
                "source; translating from scratch", job_id, lang.code,
            )
        base = list(input_lines)
        runs = [(0, total_lines)]
    else:
        base = previous
        runs = _contiguous_runs([
            i for i in range(total_lines)
            if _needs_translation(input_lines[i], previous[i])
        ])
    todo_count = sum(e - s for s, e in runs)
    kept_count = total_lines - todo_count
    all_marked = all(_extract_marker(line) is not None for line in input_lines)

    # (start index, group) work items — each run packed separately so a
    # group never spans an already-translated line.
    work: list[tuple[int, list[str]]] = []
    for run_start, run_end in runs:
        offset = run_start
        for group in pack_lines(input_lines[run_start:run_end], target_tokens=_TRANSCRIPT_CHUNK_TOKENS):
            work.append((offset, group))
            offset += len(group)
        assert offset == run_end
    prompt_template = _load_prompt()

    # Progress reporting: percent is round(100 * resolved_lines /
    # total_lines), where already-translated lines kept from a previous
    # attempt count as resolved from the start, and a line counts as
    # "resolved" only once a group finishes (translated or fallen back) —
    # never decreases, and gets an in-flight nudge while the current group
    # is still streaming so the chip doesn't sit frozen through a long
    # group. Throttled to ≤ one publish per 100 ms so a fast LLM doesn't
    # spam /events with a frame per token.
    publish_min_interval = 0.10
    last_published_at = 0.0
    last_published_pct = -1

    def _publish_pct(pct: int) -> None:
        """Persist + broadcast a progress update. Never decreases."""
        nonlocal last_published_pct, last_published_at
        pct = max(pct, last_published_pct)
        if pct == last_published_pct:
            return
        last_published_pct = pct
        last_published_at = time.monotonic()
        log.info(
            "translator publish job=%s lang=%s pct=%d",
            job_id, lang.code, pct,
        )
        _update_status(
            job_id, lang.code,
            status="running",
            progress_percent=pct,
        )
        _publish_translation_event(
            job_id, lang.code, "running", pct, None,
        )

    resolved_lines = kept_count
    _publish_pct(int(round(100 * resolved_lines / total_lines)))

    # One output slot per source line: a kept line, its translation, or (for
    # markerless output that isn't line-aligned) a whole group's output on
    # the group's first slot.
    slots: list[list[str]] = [[line] for line in base]
    total_fallback = 0
    calls = 0
    started_at = time.monotonic()

    try:
        for start, group in work:
            # Park here if the user paused the queue. The LLM call below
            # also re-checks via respect_pause=True so we don't sneak
            # past a flip that happened between iterations.
            await _checkpoint_pause_translation()

            group_len = len(group)
            group_resolved_base = resolved_lines

            def _on_delta(
                received_text: str,
                _group_len: int = group_len,
                _base: int = group_resolved_base,
            ) -> None:
                lines_seen = received_text.count("\n")
                fraction = min(0.99, lines_seen / max(1, _group_len))
                inflight = _base + fraction * _group_len
                pct = int(round(100 * inflight / total_lines))
                now = time.monotonic()
                if pct > last_published_pct and now - last_published_at >= publish_min_interval:
                    _publish_pct(pct)

            budget = _GroupBudget.for_group(group, job_id=job_id)
            try:
                output_lines, fallback_count = await _translate_group(
                    group, lang, prompt_template,
                    depth=0, budget=budget, on_delta=_on_delta, source_lang=source_lang,
                )
            finally:
                calls += budget.calls
            if len(output_lines) == group_len:
                for k, out_line in enumerate(output_lines):
                    slots[start + k] = [out_line]
            else:
                slots[start] = list(output_lines)
                for k in range(1, group_len):
                    slots[start + k] = []
            total_fallback += fallback_count
            resolved_lines += group_len

            if all_marked:
                # Checkpoint so a restart or a later failure can continue
                # from here instead of from scratch.
                _update_status(
                    job_id, lang.code,
                    status="running",
                    progress_percent=max(last_published_pct, 0),
                    text="\n".join(line for slot in slots for line in slot),
                )
            _publish_pct(int(round(100 * resolved_lines / total_lines)))
    except Exception as exc:
        log.exception("translation failed for job %s lang %s", job_id, lang.code)
        # Stored text (checkpointed or from a previous attempt) is left
        # alone so the next retry can continue from it.
        _update_status(
            job_id, lang.code,
            status="failed",
            progress_percent=0,
            error=f"translation failed: {exc}",
        )
        _publish_translation_event(
            job_id, lang.code, "failed", 0, str(exc),
        )
        return

    log.info(
        "translator: finished job=%s lang=%s calls=%d translated=%d kept=%d "
        "left=%d seconds=%.1f",
        job_id, lang.code, calls, todo_count - total_fallback, kept_count,
        total_fallback, time.monotonic() - started_at,
    )

    full = "\n".join(line for slot in slots for line in slot).strip()
    if not full:
        _update_status(
            job_id, lang.code,
            status="failed",
            progress_percent=0,
            error="LLM returned empty translation",
        )
        _publish_translation_event(
            job_id, lang.code, "failed", 0, "LLM returned empty translation",
        )
        return

    if total_fallback > 0:
        status = "partial"
        error = (
            f"{total_fallback} of {total_lines} lines could not be "
            "translated and are shown in the original language"
        )
    else:
        status = "done"
        error = None

    _update_status(
        job_id, lang.code,
        status=status,
        progress_percent=100,
        text=full,
        error=error,
    )
    _publish_translation_event(job_id, lang.code, status, 100, error)


def _load_stored_text(job_id: str, language_code: str) -> str | None:
    with session_scope() as session:
        row = session.get(TranscriptTranslation, (job_id, language_code))
        return row.text if row is not None else None


def _reusable_lines(input_lines: list[str], stored_text: str | None) -> list[str] | None:
    """The stored translation split into lines, if a retry can continue
    from it: every source line has a marker and the stored text has the
    same number of lines with the same markers in the same order.
    ``None`` → translate from scratch."""
    if not stored_text:
        return None
    stored = stored_text.splitlines()
    if len(stored) != len(input_lines):
        return None
    for src, out in zip(input_lines, stored, strict=True):
        p_src = _extract_marker(src)
        p_out = _extract_marker(out)
        if p_src is None or p_out is None or p_src[0] != p_out[0]:
            return None
    return stored


def _needs_translation(source_line: str, stored_line: str) -> bool:
    """A stored line still identical to its source is untranslated (it
    fell back last time). Marker-only lines have nothing to translate."""
    parsed = _extract_marker(source_line)
    if parsed is not None and not parsed[1].strip():
        return False
    return stored_line.strip() == source_line.strip()


def _contiguous_runs(indices: list[int]) -> list[tuple[int, int]]:
    """Sorted indices → half-open ``(start, end)`` runs."""
    runs: list[tuple[int, int]] = []
    for i in indices:
        if runs and runs[-1][1] == i:
            runs[-1] = (runs[-1][0], i + 1)
        else:
            runs.append((i, i + 1))
    return runs


async def _checkpoint_pause_translation() -> None:
    """Park if the global pause flag is set, then return when resumed.

    Same contract as ``pipeline._checkpoint_pause`` but doesn't touch
    Job.progress_stage (translations don't share that column). We just
    publish a single ``stage("paused")`` for any /events listener that
    cares, then loop on the control flag.
    """
    control = get_control()
    if not control.paused:
        return
    log.info("translator: paused — waiting for resume")
    while control.paused:
        await asyncio.sleep(0.2)
    log.info("translator: resumed")


async def _wait_for_source_text(
    job_id: str, language_code: str,
) -> tuple[str, str | None] | None:
    """Poll until source transcript text is available, then return
    ``(text, source_lang)`` — ``source_lang`` is the job's own
    ``transcript_language`` (may be ``None`` if never detected), threaded
    through explicitly so the echo check's same-language exception (see
    ``_group_is_echo``) never has to guess.

    Source preference (in order):
    1. ``Job.raw_segments_json`` rendered as one-line-per-segment via
       ``timecodes.format_segments_as_marked_text`` — gives the translator
       the same fine-grained granularity as the Transcript tab UI, so
       translated transcripts inherit it.
    2. ``Job.raw_text`` (the 30 s-bucketed shape) as a fallback for
       legacy jobs and pre-mlx-patch runs where segments weren't saved.

    Returns ``None`` (and records a failed translation row) when:
    - the parent job no longer exists,
    - the parent job entered ``failed`` status before producing text.

    Polling cadence: 3 s. Whisper transcription of a long podcast takes
    minutes; one DB read every 3 s is negligible. We could swap this for
    a broker subscription on the per-job channel waiting for
    ``stage("ready")`` — but polling keeps this module independent of
    that plumbing and is plenty fast for the user-facing UX.
    """
    while True:
        with session_scope() as session:
            job = session.get(Job, job_id)
            if job is None:
                log.info("translator: job %s gone while waiting for source", job_id)
                return None
            # Prefer fine-grained segments when present.
            text = _source_text_from_job(job)
            if text:
                source_lang = getattr(job, "transcript_language", None)
                return text, source_lang
            if job.status == "failed":
                err = "parent job failed during extraction"
                _update_status(
                    job_id, language_code,
                    status="failed",
                    progress_percent=0,
                    error=err,
                )
                _publish_translation_event(
                    job_id, language_code, "failed", 0, err,
                )
                return None
        await asyncio.sleep(3.0)


def _source_text_from_job(job: Any) -> str:
    """Best source text for translation. Empty string when neither is ready.

    Mirrors ``api.jobs._build_segments_text`` semantics — fine-grained
    when ``raw_segments_json`` is set, ``raw_text`` otherwise.
    """
    raw_segments_json = getattr(job, "raw_segments_json", None)
    if raw_segments_json:
        try:
            segments = json.loads(raw_segments_json)
        except (TypeError, ValueError):
            segments = None
        if isinstance(segments, list) and segments:
            fine_text = timecodes.format_segments_as_marked_text(segments)
            if fine_text.strip():
                return fine_text
    return job.raw_text or ""


def _update_status(
    job_id: str,
    language_code: str,
    *,
    status: str,
    progress_percent: int,
    text: str | None = None,
    error: str | None = None,
) -> None:
    """Single source of truth for writing to a translation row.

    Always sets ``updated_at`` and only writes ``text`` / ``error`` when
    explicitly provided (so transient progress updates don't accidentally
    clear them). Callers that need to CLEAR a stale ``error`` from a
    previous ``partial``/``failed`` run must reset the row explicitly
    (see ``_reset_failed_rows``) — a completed ``done`` run passes
    ``error=None`` and relies on that prior reset, not on this function.
    """
    with session_scope() as session:
        row = session.get(TranscriptTranslation, (job_id, language_code))
        if row is None:
            log.warning(
                "translator: row gone for %s/%s before status=%s",
                job_id, language_code, status,
            )
            return
        row.status = status
        row.progress_percent = progress_percent
        if text is not None:
            row.text = text
        if error is not None:
            row.error = error
        row.updated_at = utcnow()
        session.add(row)


def _row_summary(row: TranscriptTranslation) -> dict[str, Any]:
    return {
        "language_code": row.language_code,
        "status": row.status,
        "progress_percent": int(row.progress_percent),
        "error": row.error,
    }


def _publish_translation_event(
    job_id: str,
    language_code: str,
    status: str,
    progress_percent: int,
    error: str | None,
) -> None:
    """Emit a ``transcript_translation`` event on both the per-job broker
    (so /ai/stream subscribers see it for the current job) AND the global
    event broker (so /events subscribers — including the sidepanel — get
    the update for chips).
    """
    payload = {
        "kind": "transcript_translation",
        "job_id": job_id,
        "language_code": language_code,
        "status": status,
        "progress_percent": progress_percent,
        "error": error,
    }
    # Per-job broker (in-flight Q&A / summary subscribers).
    get_broker().publish(job_id, payload)
    # Also re-use the job_event channel as a coarse "something changed
    # on this job" signal so the sidepanel's existing subscription picks
    # it up without needing a new event type.
    try:
        get_event_broker().publish(
            job_event("translation_updated", {"id": job_id, **payload})
        )
    except Exception:
        # Broker hiccup must not roll back the translation write itself.
        log.debug("translator: failed to publish translation event", exc_info=True)
    # Repo helpers also exist to refresh JobDetails on subscribers that
    # poll — but the broker fan-out is enough for the sidepanel.
    _ = repo  # silence unused-import lint when repo isn't called here


def _load_prompt() -> str:
    p = Path(__file__).resolve().parent.parent / "prompts" / "transcript_translate.txt"
    return p.read_text(encoding="utf-8")


__all__ = [
    "enqueue_translation",
    "retry_all_failed",
    "re_enqueue_running_on_startup",
]
