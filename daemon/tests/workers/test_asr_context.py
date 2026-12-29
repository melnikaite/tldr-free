"""Tests for workers.asr_context and the ASR ``prompt`` plumbing in transcribe."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from src.workers import asr_context, transcribe
from src.workers.asr_context import build_context_prompt


def _payload(end: float, text: str = "hello there") -> dict:
    return {"segments": [{"start": 0.0, "end": end, "text": text}], "language": "en"}


# --- build_context_prompt ---------------------------------------------------


def test_cleans_description() -> None:
    desc = "\n".join([
        "A talk about Zorbix and the Quellan protocol.",
        "",
        "00:00 Intro",
        "1:02:03 - Deep dive into Quellan",
        "[12:34] Questions",
        "Instagram: https://example.invalid/zorbix",
        "More at https://example.invalid/page and in the notes below",
        "Write to host@example.invalid for details",
        "#zorbix #quellan",
        "🔥🔥🔥 !!!",
        "---",
        "Intro",
        "Zorbix Weekly",
    ])
    out = build_context_prompt("Zorbix Weekly", desc)
    assert out is not None
    lines = out.split("\n")
    assert lines[0] == "Zorbix Weekly"
    assert lines.count("Zorbix Weekly") == 1
    assert "Intro" in lines and lines.count("Intro") == 1
    assert "Deep dive into Quellan" in lines
    assert "Questions" in lines
    assert "zorbix quellan" in lines
    assert "More at and in the notes below" in lines
    assert "Write to for details" in lines
    assert not any("Instagram" in line for line in lines)
    assert "http" not in out and "@" not in out and "#" not in out
    assert "Title:" not in out


def test_none_and_non_str() -> None:
    assert build_context_prompt(None, None) is None
    assert build_context_prompt(123, ["x"]) is None
    assert build_context_prompt("  ", "https://example.invalid\n🔥") is None
    assert build_context_prompt(None, "Only a description") == "Only a description"
    assert build_context_prompt("Just a title", 42) == "Just a title"


def test_cap_at_word_boundary_title_first() -> None:
    desc = " ".join(f"word{i}" for i in range(500))
    out = build_context_prompt("Plorbin Show", desc)
    assert out is not None
    assert out.startswith("Plorbin Show\n")
    assert len(out) <= asr_context.MAX_CONTEXT_CHARS
    assert out.split()[-1].startswith("word")
    assert desc.split().count(out.split()[-1]) == 1  # last word is whole


# --- transcribe plumbing ----------------------------------------------------


@pytest.mark.asyncio
async def test_post_audio_sends_prompt_field_only_when_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"x" * 16)
    bodies: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.read())
        return httpx.Response(200, json=_payload(1.0))

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        transcribe.httpx, "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )

    await transcribe._post_audio(audio)
    token = transcribe._context_prompt.set("Glimmer Valley Talks")
    try:
        await transcribe._post_audio(audio)
    finally:
        transcribe._context_prompt.reset(token)

    assert b'name="prompt"' not in bodies[0]
    assert b'name="prompt"' in bodies[1]
    assert b"Glimmer Valley Talks" in bodies[1]


@pytest.mark.asyncio
async def test_prompt_reaches_single_request_and_diagnostics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"x" * 1024)
    seen: list[str | None] = []

    async def fake_post(_path: Path, **_kwargs: object) -> dict:
        seen.append(transcribe._context_prompt.get())
        return _payload(10.0)

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    monkeypatch.setattr(transcribe, "_cut_audio_segment", lambda *a, **k: None)

    result = await transcribe.transcribe_audio(audio, total_duration=10.0, context_prompt="Topic X")
    assert seen and all(p == "Topic X" for p in seen)
    assert result.diagnostics is not None
    assert result.diagnostics.context_prompt_chars == len("Topic X")
    assert transcribe._context_prompt.get() is None

    seen.clear()
    result = await transcribe.transcribe_audio(audio, total_duration=10.0)
    assert seen and all(p is None for p in seen)
    assert result.diagnostics is not None
    assert result.diagnostics.context_prompt_chars == 0


@pytest.mark.asyncio
async def test_prompt_reaches_chunks_and_413_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"x" * 1024)
    c0, c1 = tmp_path / "c0.opus", tmp_path / "c1.opus"
    c0.write_bytes(b"0")
    c1.write_bytes(b"1")
    monkeypatch.setattr(transcribe, "_split_audio", lambda *a, **k: [(c0, 0.0), (c1, 5.0)])
    monkeypatch.setattr(transcribe, "_cut_audio_segment", lambda *a, **k: None)
    request = httpx.Request("POST", "http://localhost/v1/audio/transcriptions")
    response = httpx.Response(413, request=request)
    seen: dict[Path, str | None] = {}

    async def fake_post(path: Path, **_kwargs: object) -> dict:
        seen[path] = transcribe._context_prompt.get()
        if path == audio:
            raise httpx.HTTPStatusError("413", request=request, response=response)
        return _payload(5.0)

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    await transcribe.transcribe_audio(audio, total_duration=10.0, context_prompt="Topic Y")
    assert seen == {audio: "Topic Y", c0: "Topic Y", c1: "Topic Y"}


@pytest.mark.asyncio
async def test_prompt_reaches_coverage_rechecks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"x" * 1024)
    monkeypatch.setattr(transcribe, "_RETRY_BACKOFF_SECONDS", 0.0)

    def fake_cut(src_path: Path, start: float, duration: float) -> Path:
        p = src_path.parent / f"retry-{start:.0f}.opus"
        p.write_bytes(b"r")
        return p

    monkeypatch.setattr(transcribe, "_cut_audio_segment", fake_cut)
    seen: list[tuple[Path, str | None]] = []

    async def fake_post(path: Path, **_kwargs: object) -> dict:
        seen.append((path, transcribe._context_prompt.get()))
        return _payload(5.0, "some words spoken here")

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    await transcribe.transcribe_audio(audio, total_duration=120.0, context_prompt="Topic Z")
    assert any(p != audio for p, _ in seen), "expected at least one recheck request"
    assert all(prompt == "Topic Z" for _, prompt in seen)


@pytest.mark.asyncio
async def test_concurrent_calls_keep_separate_prompts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    a = tmp_path / "a.opus"
    b = tmp_path / "b.opus"
    a.write_bytes(b"a" * 1024)
    b.write_bytes(b"b" * 1024)
    seen: list[tuple[Path, str | None]] = []

    async def fake_post(path: Path, **_kwargs: object) -> dict:
        await asyncio.sleep(0.01)
        seen.append((path, transcribe._context_prompt.get()))
        await asyncio.sleep(0.01)
        seen.append((path, transcribe._context_prompt.get()))
        return _payload(10.0)

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    monkeypatch.setattr(transcribe, "_cut_audio_segment", lambda *a, **k: None)
    await asyncio.gather(
        transcribe.transcribe_audio(a, total_duration=10.0, context_prompt="Alpha"),
        transcribe.transcribe_audio(b, total_duration=10.0, context_prompt="Beta"),
    )
    assert {(p.name, v) for p, v in seen} == {("a.opus", "Alpha"), ("b.opus", "Beta")}
