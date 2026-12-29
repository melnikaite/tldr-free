"""runner: optional ASR context prompt (whisper.context_prompt)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from src.workers import runner as runner_mod
from src.workers.queue import WhisperQueue, WhisperTask
from tests.workers.test_runner import _FakeJob, _FakeRepo, _wait_until

_SEGMENTS = [{"start": 0.0, "end": 5.0, "text": "Some speech here."}]


async def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    job: _FakeJob,
    metadata: dict[str, Any],
    enabled: bool,
) -> tuple[list[str], list[dict[str, Any]], _FakeRepo]:
    events: list[str] = []
    transcribe_calls: list[dict[str, Any]] = []
    repo = _FakeRepo({job.id: job})
    audio_file = tmp_path / "a.opus"
    audio_file.write_bytes(b"\x00" * 8)

    async def fake_download_audio(**_k: Any) -> tuple[Path, float | None]:
        events.append("download")
        return audio_file, 900.0

    async def fake_transcribe_audio(audio_path: Path, **kwargs: Any) -> Any:
        from src.workers.transcribe import TranscribeResult
        events.append("transcribe")
        transcribe_calls.append(kwargs)
        return TranscribeResult(segments=_SEGMENTS, language="en", duration_seconds=900.0)

    async def fake_metadata(**_k: Any) -> dict[str, Any]:
        events.append("metadata")
        return metadata

    async def fake_stream_summarize(text: str, **_k: Any):
        yield "Summary."

    cfg = runner_mod.get_config()
    monkeypatch.setattr(cfg.whisper, "context_prompt", enabled)
    monkeypatch.setattr(runner_mod.youtube, "download_audio", fake_download_audio)
    monkeypatch.setattr(runner_mod.transcribe, "transcribe_audio", fake_transcribe_audio)
    monkeypatch.setattr(runner_mod.youtube, "fetch_video_metadata", fake_metadata)
    monkeypatch.setattr(runner_mod.transcribe, "probe_url_duration", lambda *a, **k: _none())
    monkeypatch.setattr(runner_mod.llm_summary, "stream_summarize", fake_stream_summarize)
    monkeypatch.setattr(runner_mod, "_audio_dir", lambda: tmp_path)

    q = WhisperQueue()
    await q.put(WhisperTask(job_id=job.id, url=job.url, cookies=[], page_text="unused"))
    worker = asyncio.create_task(runner_mod.whisper_worker(q, repo))
    await _wait_until(lambda: q.snapshot() == (0, 0) and bool(repo.done_calls or repo.failed_calls))
    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)
    assert repo.failed_calls == []
    return events, transcribe_calls, repo


async def _none() -> None:
    return None


_YT_META = {
    "title": "Grobnik Explains Flurb",
    "description": "All about Flurb.\nhttps://example.invalid/x",
    "language": "en",
    "extractor": "youtube",
}


@pytest.mark.asyncio
async def test_off_no_kwarg_and_metadata_after_transcription(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    job = _FakeJob(id="j1", url="https://www.youtube.com/watch?v=abc")
    events, calls, _ = await _run(monkeypatch, tmp_path, job=job, metadata=_YT_META, enabled=False)
    assert events == ["download", "transcribe", "metadata"]
    assert "context_prompt" not in calls[0]
    assert calls[0]["metadata_language"] is None


@pytest.mark.asyncio
async def test_on_youtube_single_probe_with_title_and_description(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    job = _FakeJob(id="j2", url="https://www.youtube.com/watch?v=abc", title="stale title")
    events, calls, repo = await _run(monkeypatch, tmp_path, job=job, metadata=_YT_META, enabled=True)
    assert events.count("metadata") == 1
    assert events.index("metadata") < events.index("transcribe")
    assert calls[0]["context_prompt"] == "Grobnik Explains Flurb\nAll about Flurb."
    assert calls[0]["metadata_language"] is None
    assert repo.done_calls[0]["title"] == "Grobnik Explains Flurb"


@pytest.mark.asyncio
async def test_on_youtube_failed_probe_sends_no_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    job = _FakeJob(id="j3", url="https://www.youtube.com/watch?v=abc", title="maybe stale")
    events, calls, _ = await _run(monkeypatch, tmp_path, job=job, metadata={}, enabled=True)
    assert events.count("metadata") == 1
    assert "context_prompt" not in calls[0]


@pytest.mark.asyncio
async def test_on_media_generic_extractor_uses_page_title(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    job = _FakeJob(
        id="j4", url="https://cdn.example.invalid/f.mp3", kind="media", title="Wobbleton Radio Hour",
    )
    meta = {"title": "f", "extractor": "generic", "description": "Episode on Quarnish.", "language": "de"}
    events, calls, _ = await _run(monkeypatch, tmp_path, job=job, metadata=meta, enabled=True)
    assert events.count("metadata") == 1
    assert calls[0]["context_prompt"] == "Wobbleton Radio Hour\nEpisode on Quarnish."
    assert calls[0]["metadata_language"] == "de"
