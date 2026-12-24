"""Translator salvage, per-group work budget, continue-on-retry and logging.

Complements ``test_translator_alignment.py``: here a model that merges a
line into its neighbour must cost only the broken region, a hard group
must not starve later groups, and a retry must continue from the stored
text instead of starting over.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from src.llm import client as llm_client
from src.llm.languages import normalize_lang
from src.storage import repo
from src.storage.db import (
    TranscriptTranslation,
    dispose_engine,
    init_engine,
    session_scope,
)
from src.storage.migrations import run_migrations
from src.workers import translator

_RU = normalize_lang("ru")
_PROMPT = "{transcript}"
_LINE_RE = re.compile(r"^(\[\d{2}:\d{2}\])(.*)$")


@pytest.fixture
def isolated_db(tmp_path: Path):
    engine = init_engine(tmp_path / "translator_salvage.db")
    run_migrations(engine)
    try:
        yield engine
    finally:
        dispose_engine()


def _lines(n: int, word: str = "hello") -> list[str]:
    return [f"[{i // 60:02d}:{i % 60:02d}] {word} {i}" for i in range(n)]


def _prompt_lines(prompt: str) -> list[str]:
    marker = "Input transcript:\n"
    if marker in prompt:
        prompt = prompt.split(marker, 1)[1]
    prompt = re.sub(r"(?m)^(\[[\d:]+\]) … ", r"\1 ", prompt)  # undo break annotation
    prompt = re.sub(r"(?m) …$", "", prompt)
    return [line for line in prompt.rstrip("\n").split("\n") if _LINE_RE.match(line)]


def _translate(line: str, tag: str = "tr") -> str:
    m = _LINE_RE.match(line)
    assert m is not None
    return f"{m.group(1)} {tag}{m.group(2)}"


def _seed_job(raw_text: str) -> Any:
    job = repo.create_job(url="https://x/salvage", kind="media", title="T")
    repo.mark_done(
        job.id, raw_text=raw_text, summary_md="ok",
        transcript_source="whisper", transcript_language="en",
    )
    return repo.get_job(job.id)


async def _drain() -> None:
    for _ in range(500):
        if not translator._BACKGROUND_TASKS:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("translator did not finish")


def _row(job_id: str) -> TranscriptTranslation:
    with session_scope() as session:
        row = session.get(TranscriptTranslation, (job_id, "ru"))
        assert row is not None
        session.expunge(row)
        return row


# ---------------------------------------------------------------------------
# Salvage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_merged_line_redoes_only_the_broken_region(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = _lines(8)
    prompts: list[list[str]] = []

    async def stub(prompt: str, **_kw: Any) -> AsyncIterator[str]:
        src = _prompt_lines(prompt)
        prompts.append(src)
        tag = f"call{len(prompts)}"
        out = []
        skip = False
        for i, line in enumerate(src):
            if skip:
                skip = False
                continue
            if len(src) == 8 and i == 3:
                # Merge line 4's text into line 3 and drop marker [00:04].
                out.append(_translate(line, tag) + " +" + src[4].split("] ", 1)[1])
                skip = True
                continue
            out.append(_translate(line, tag))
        yield "\n".join(out) + "\n"

    monkeypatch.setattr(llm_client, "stream_complete", stub)
    output, fallback = await translator._translate_group(lines, _RU, _PROMPT, depth=0)

    assert fallback == 0
    assert len(prompts) == 2
    assert prompts[1] == lines[3:5]
    assert len(output) == 8
    for i in (0, 1, 2, 5, 6, 7):
        assert output[i] == _translate(lines[i], "call1")
    for i in (3, 4):
        assert output[i] == _translate(lines[i], "call2")


def _long_src(i: int) -> str:
    return f"[00:{i:02d}] " + f"source sentence number {i} ".ljust(50, "x")


def test_broken_regions_grow_over_suspicious_neighbours() -> None:
    sources = [_long_src(i).split("] ", 1)[1] for i in range(8)]
    ratios: list[float | None] = [1.81, 0.2, None, 0.79, 0.85, 0.85, 0.9, 0.8]
    matched = [None if r is None else "y" * round(50 * r) for r in ratios]
    assert translator._broken_regions(sources, matched) == [(0, 3)]


@pytest.mark.asyncio
async def test_ratio_case_redoes_lines_zero_to_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = [_long_src(i) for i in range(8)]
    ratios: list[float | None] = [1.81, 0.2, None, 0.79, 0.85, 0.85, 0.9, 0.8]
    prompts: list[list[str]] = []

    async def stub(prompt: str, **_kw: Any) -> AsyncIterator[str]:
        src = _prompt_lines(prompt)
        prompts.append(src)
        if len(prompts) == 1:
            out = [
                f"{line.split(']', 1)[0]}] " + "y" * round(50 * r)
                for line, r in zip(src, ratios, strict=True) if r is not None
            ]
        else:
            out = [_translate(line, "fix") for line in src]
        yield "\n".join(out) + "\n"

    monkeypatch.setattr(llm_client, "stream_complete", stub)
    output, fallback = await translator._translate_group(lines, _RU, _PROMPT, depth=0)

    assert fallback == 0
    assert prompts[1] == lines[0:3]
    assert len(prompts) == 2
    assert output[:3] == [_translate(line, "fix") for line in lines[:3]]
    assert output[3].endswith("y" * round(50 * 0.79))


@pytest.mark.asyncio
async def test_kept_lines_echo_is_not_salvaged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matched lines all identical to the source → no salvage, bisect."""
    lines = _lines(4)
    prompts: list[list[str]] = []

    async def stub(prompt: str, **_kw: Any) -> AsyncIterator[str]:
        src = _prompt_lines(prompt)
        prompts.append(src)
        if len(prompts) == 1:
            yield "\n".join(src[:3]) + "\n"  # echo, last marker missing
        else:
            yield "\n".join(_translate(line) for line in src) + "\n"

    monkeypatch.setattr(llm_client, "stream_complete", stub)
    output, fallback = await translator._translate_group(
        lines, _RU, _PROMPT, depth=0, source_lang="en",
    )
    assert fallback == 0
    assert prompts[1] == lines[:2]  # bisected, not salvaged
    assert output == [_translate(line) for line in lines]


# ---------------------------------------------------------------------------
# Per-group budget, end to end
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hard_group_does_not_starve_later_groups(
    isolated_db, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(translator, "_TRANSCRIPT_CHUNK_TOKENS", 60)
    lines = _lines(10, "hard") + _lines(60)[10:]
    job = _seed_job("\n".join(lines) + "\n")
    groups = translator.pack_lines(lines, target_tokens=60)
    assert len(groups) >= 4

    async def stub(prompt: str, **_kw: Any) -> AsyncIterator[str]:
        out = []
        for line in _prompt_lines(prompt):
            out.append("garbage" if " hard " in line else _translate(line))
        yield "\n".join(out) + "\n"

    monkeypatch.setattr(llm_client, "stream_complete", stub)
    await translator.enqueue_translation(job.id, "ru")
    await _drain()

    row = _row(job.id)
    assert row.status == "partial"
    assert row.text is not None
    out = row.text.split("\n")
    assert len(out) == 60
    for i in range(10, 60):
        assert out[i] == _translate(lines[i])
    assert row.error is not None and row.error.startswith("10 of 60")


@pytest.mark.asyncio
async def test_model_failing_every_call_is_bounded(
    isolated_db, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(translator, "_TRANSCRIPT_CHUNK_TOKENS", 200)
    lines = _lines(120)
    job = _seed_job("\n".join(lines) + "\n")
    groups = translator.pack_lines(lines, target_tokens=200)
    calls = 0

    async def stub(prompt: str, **_kw: Any) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        yield "nothing useful\n"

    monkeypatch.setattr(llm_client, "stream_complete", stub)
    await translator.enqueue_translation(job.id, "ru")
    await _drain()

    bound = sum(
        translator._GROUP_BUDGET_FACTOR * translator._call_cost(g) for g in groups
    ) // translator._CALL_OVERHEAD_TOKENS
    assert len(groups) <= calls <= bound
    row = _row(job.id)
    assert row.status == "partial"
    assert row.text == "\n".join(lines)


# ---------------------------------------------------------------------------
# Retry continues
# ---------------------------------------------------------------------------


def _recording_stub(prompts: list[list[str]], tag: str = "new") -> Any:
    async def stub(prompt: str, **_kw: Any) -> AsyncIterator[str]:
        src = _prompt_lines(prompt)
        prompts.append(src)
        yield "\n".join(_translate(line, tag) for line in src) + "\n"
    return stub


@pytest.mark.asyncio
async def test_retry_translates_only_remaining_lines(
    isolated_db, monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = _lines(6) + ["[00:06]"]  # marker-only line: nothing to translate
    job = _seed_job("\n".join(lines) + "\n")
    stored = [_translate(lines[i], "old") for i in range(6)] + ["[00:06]"]
    stored[2] = lines[2]
    stored[3] = lines[3]
    with session_scope() as session:
        session.add(TranscriptTranslation(
            job_id=job.id, language_code="ru", status="partial",
            progress_percent=100, text="\n".join(stored), error="2 of 7 lines ...",
        ))

    published: list[tuple[str, int]] = []
    orig = translator._publish_translation_event

    def spy(job_id: str, code: str, status: str, pct: int, err: str | None) -> None:
        published.append((status, pct))
        orig(job_id, code, status, pct, err)

    monkeypatch.setattr(translator, "_publish_translation_event", spy)
    prompts: list[list[str]] = []
    monkeypatch.setattr(llm_client, "stream_complete", _recording_stub(prompts))

    await translator.retry_all_failed(job.id)
    await _drain()

    assert prompts == [lines[2:4]]
    row = _row(job.id)
    assert row.status == "done"
    assert row.error is None
    expected = list(stored)
    expected[2] = _translate(lines[2], "new")
    expected[3] = _translate(lines[3], "new")
    assert row.text == "\n".join(expected)
    running = [pct for status, pct in published if status == "running"]
    assert running[0] == round(100 * 5 / 7)
    assert running == sorted(running)


@pytest.mark.asyncio
async def test_retry_with_mismatching_source_starts_over(
    isolated_db, monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = _lines(4)
    job = _seed_job("\n".join(lines) + "\n")
    stale = [_translate(line, "old") for line in _lines(5)]  # different line count
    with session_scope() as session:
        session.add(TranscriptTranslation(
            job_id=job.id, language_code="ru", status="partial",
            progress_percent=100, text="\n".join(stale), error="x",
        ))
    prompts: list[list[str]] = []
    monkeypatch.setattr(llm_client, "stream_complete", _recording_stub(prompts))

    await translator.retry_all_failed(job.id)
    await _drain()

    assert prompts == [lines]
    assert _row(job.id).text == "\n".join(_translate(line, "new") for line in lines)


@pytest.mark.asyncio
async def test_exception_during_retry_keeps_text(
    isolated_db, monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = _lines(4)
    job = _seed_job("\n".join(lines) + "\n")
    stored = "\n".join([_translate(lines[0], "old"), *lines[1:]])
    with session_scope() as session:
        session.add(TranscriptTranslation(
            job_id=job.id, language_code="ru", status="partial",
            progress_percent=100, text=stored, error="3 of 4",
        ))

    async def boom(*_a: Any, **_kw: Any) -> AsyncIterator[str]:
        raise RuntimeError("backend down")
        yield  # pragma: no cover

    monkeypatch.setattr(llm_client, "stream_complete", boom)
    await translator.retry_all_failed(job.id)
    await _drain()

    row = _row(job.id)
    assert row.status == "failed"
    assert row.text == stored

    # The next retry (fresh enqueue on the failed row) continues from it.
    prompts: list[list[str]] = []
    monkeypatch.setattr(llm_client, "stream_complete", _recording_stub(prompts))
    await translator.enqueue_translation(job.id, "ru")
    await _drain()
    assert prompts == [lines[1:]]
    row = _row(job.id)
    assert row.status == "done"
    assert row.text is not None and row.text.split("\n")[0] == _translate(lines[0], "old")


@pytest.mark.asyncio
async def test_restart_mid_retry_continues(
    isolated_db, monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = _lines(6)
    job = _seed_job("\n".join(lines) + "\n")
    checkpoint = [_translate(line, "old") for line in lines[:3]] + lines[3:]
    with session_scope() as session:
        session.add(TranscriptTranslation(
            job_id=job.id, language_code="ru", status="running",
            progress_percent=50, text="\n".join(checkpoint),
        ))
    prompts: list[list[str]] = []
    monkeypatch.setattr(llm_client, "stream_complete", _recording_stub(prompts))

    assert translator.re_enqueue_running_on_startup() == 1
    await _drain()

    assert prompts == [lines[3:]]
    row = _row(job.id)
    assert row.status == "done"
    assert row.text == "\n".join(
        checkpoint[:3] + [_translate(line, "new") for line in lines[3:]]
    )


def test_search_still_finds_the_job_during_a_retry(isolated_db) -> None:
    job = _seed_job("[00:00] plain\n")
    with session_scope() as session:
        session.add(TranscriptTranslation(
            job_id=job.id, language_code="ru", status="failed",
            progress_percent=0, text="[00:00] zyxwordcheckpoint",
        ))
    items, _total = repo.list_jobs(q="zyxwordcheckpoint")
    assert [i.id for i in items] == [job.id]


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rejection_is_logged_without_transcript_text(
    isolated_db, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    lines = _lines(4, "secretsourceword")
    job = _seed_job("\n".join(lines) + "\n")

    async def stub(prompt: str, **_kw: Any) -> AsyncIterator[str]:
        src = _prompt_lines(prompt)
        out = [_translate(line, "secrettranslatedword") for line in src]
        if len(src) == 4:
            out.pop(2)
        yield "\n".join(out) + "\n"

    monkeypatch.setattr(llm_client, "stream_complete", stub)
    caplog.set_level(logging.INFO, logger="src.workers.translator")
    await translator.enqueue_translation(job.id, "ru")
    await _drain()

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "missing 1 of 4 markers ([00:02])" in m and "salvage" in m and job.id in m
        for m in warnings
    )
    assert any("finished" in r.getMessage() for r in caplog.records)
    for record in caplog.records:
        msg = record.getMessage()
        assert "secretsourceword" not in msg
        assert "secrettranslatedword" not in msg


# ---------------------------------------------------------------------------
# Mid-sentence break annotation
# ---------------------------------------------------------------------------


def test_annotate_breaks_marks_mid_sentence_lines() -> None:
    lines = [
        "[00:00] Well, the plan was",
        "[00:01] to leave early:",
        "[00:02] at dawn.",
        "[00:03] \"Really?\"",
        "[00:04] 我们走吧。",
        "[00:05] and then...",
        "[00:06] fine",
        "[00:07]",
    ]
    annotated, added = translator._annotate_breaks(lines)
    assert annotated == [
        "[00:00] Well, the plan was …",
        "[00:01] … to leave early: …",
        "[00:02] … at dawn.",
        "[00:03] \"Really?\"",
        "[00:04] 我们走吧。",
        "[00:05] and then...",
        "[00:06] fine …",
        "[00:07]",
    ]
    assert added[0] == (False, True)
    assert added[1] == (True, True)
    assert added[5] == (False, False)


def test_strip_breaks_removes_only_added_ellipses() -> None:
    added = {0: (False, True), 1: (True, True), 2: (True, False), 3: (False, False)}
    output = [
        "[00:00] first part…",          # glued, no space
        "[00:01] ... middle part",      # leading three dots
        "continued «quoted …»",         # trailing one inside a quote on a continuation line
        "[00:02] end.",                 # model dropped the leading ellipsis
        "[00:03] own ending...",        # source had it: keep
    ]
    assert translator._strip_breaks(output, added) == [
        "[00:00] first part",
        "[00:01] middle part",
        "continued «quoted»",
        "[00:02] end.",
        "[00:03] own ending...",
    ]


@pytest.mark.asyncio
async def test_stream_group_sends_annotation_and_returns_clean_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    async def stub(prompt: str, **_kw: Any) -> AsyncIterator[str]:
        seen.append(prompt)
        yield "[00:00] eins zwei …\n[00:01] … drei.\n"

    monkeypatch.setattr(llm_client, "stream_complete", stub)
    out = await translator._stream_group(
        ["[00:00] one two", "[00:01] three."], _RU, _PROMPT,
    )
    assert seen == ["[00:00] one two …\n[00:01] … three."]
    assert [line for line in out if line] == ["[00:00] eins zwei", "[00:01] drei."]


# ---------------------------------------------------------------------------
# Runaway line
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_aborts_a_single_runaway_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = 0

    async def stub(prompt: str, **_kw: Any) -> AsyncIterator[str]:
        nonlocal chunks
        yield "[00:00] ok.\n[00:01] "
        for _ in range(5000):
            chunks += 1
            yield "what, "

    monkeypatch.setattr(llm_client, "stream_complete", stub)
    out = await translator._stream_group(
        ["[00:00] fine.", "[00:01] What, what the, what."], _RU, _PROMPT,
    )
    assert out.runaway
    assert chunks < 100


def test_runaway_line_counts_as_missing_but_keeps_predecessor() -> None:
    lines = [f"[00:0{i}] short line {i}." for i in range(4)]
    output = [_translate(line) for line in lines]
    output[2] = "[00:02] " + "what, " * 60
    check = translator._check_translation(lines, output, source_lang="en", target_lang="ru")
    assert check.aligned is None
    assert "runaway 1 of 4 lines ([00:02])" in check.reason
    assert "missing" not in check.reason
    assert check.regions == [(2, 3)]
    assert check.kept is not None and check.kept[1] == output[1]
    assert translator._align_translation(lines, output) is None


@pytest.mark.asyncio
async def test_runaway_line_is_redone_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [f"[00:0{i}] short line {i}." for i in range(4)]
    prompts: list[list[str]] = []

    async def stub(prompt: str, **_kw: Any) -> AsyncIterator[str]:
        src = _prompt_lines(prompt)
        prompts.append(src)
        out = [_translate(line) for line in src]
        if len(src) == 4:
            out[2] = "[00:02] " + "what, " * 60
        yield "\n".join(out) + "\n"

    monkeypatch.setattr(llm_client, "stream_complete", stub)
    output, fallback = await translator._translate_group(lines, _RU, _PROMPT, depth=0)
    assert fallback == 0
    assert prompts[1] == [lines[2]]
    assert output == [_translate(line) for line in lines]


@pytest.mark.asyncio
async def test_single_line_runaway_retries_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def stub(prompt: str, **_kw: Any) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield "[00:00] "
            for _ in range(500):
                yield "what, "
        else:
            yield "[00:00] fine.\n"

    monkeypatch.setattr(llm_client, "stream_complete", stub)
    output, fallback = await translator._translate_group(
        ["[00:00] What, what."], _RU, _PROMPT, depth=0,
    )
    assert (output, fallback, calls) == (["[00:00] fine."], 0, 2)


def test_markerless_aborted_call_is_a_runaway_failure() -> None:
    out = translator._StreamOutput(["some prose " * 50])
    out.runaway = True
    check = translator._check_translation(["plain prose line"], out)
    assert check.aligned is None and check.reason == "runaway line"
