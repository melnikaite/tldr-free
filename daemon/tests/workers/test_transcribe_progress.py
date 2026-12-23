"""Estimated percent for the ``transcribing`` stage — maths, ticker, the
runner/broker/API plumbing. All data invented."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from src.storage import repo
from src.storage.db import dispose_engine, init_engine
from src.storage.migrations import run_migrations
from src.workers import broker as broker_mod
from src.workers import runner as runner_mod
from src.workers import transcribe
from src.workers import transcribe_progress as tp
from src.workers.broker import get_broker, get_event_broker, get_stage_percent, stage_event
from src.workers.queue import WhisperQueue, WhisperTask
from tests.workers.test_runner import _FakeJob, _FakeRepo, _wait_until


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


# --------------------------------------------------------------------- maths


def test_no_history_and_nothing_finished_gives_no_percent() -> None:
    clock = _Clock()
    p = tp.TranscribeProgress(600, None, clock=clock)
    assert p.percent() is None
    p.request_started(300)
    clock.t += 100
    assert p.percent() is None


def test_unknown_duration_gives_no_percent() -> None:
    p = tp.TranscribeProgress(None, 0.1, clock=_Clock())
    p.request_started(300)
    assert p.percent() is None
    assert tp.TranscribeProgress(0, 0.1).percent() is None


def test_history_rate_drives_in_request_estimate_and_caps_below_chunk_end() -> None:
    clock = _Clock()
    p = tp.TranscribeProgress(1000, 0.1, clock=clock)  # 0.1 wall-s per audio-s
    p.request_started(1000)
    assert p.percent() == 0
    clock.t += 42  # 420 audio-s
    assert p.percent() == 42
    clock.t += 58  # expected end: already slowing down
    at_expected_end = p.percent()
    assert at_expected_end is not None and 85 <= at_expected_end < 95
    clock.t += 20  # a moderate overrun still moves
    later = p.percent()
    assert later is not None and at_expected_end < later <= 98
    clock.t += 1000
    assert p.percent() in (97, 98)  # held at the cap, never 100


def test_finished_chunk_corrects_and_own_rate_wins() -> None:
    clock = _Clock()
    p = tp.TranscribeProgress(1000, 0.01, clock=clock)  # history: far too fast
    p.request_started(500)
    clock.t += 10  # estimate 1000 audio-s, capped just below 98% of 500
    assert p.percent() == 48
    p.request_finished(500, 100.0)  # own rate: 0.2
    assert p.rate() == pytest.approx(0.2)
    assert p.percent() == 50
    p.request_started(500)
    clock.t += 20  # 100 audio-s at own rate
    assert p.percent() == 60


def test_percent_never_decreases_and_max_99() -> None:
    clock = _Clock()
    p = tp.TranscribeProgress(100, 0.01, clock=clock)
    p.request_started(50)
    clock.t += 10
    first = p.percent()
    assert first == 49
    p.request_failed()  # nothing running any more: holds, doesn't drop
    assert p.percent() == first
    p.request_finished(100, 1.0)
    assert p.percent() == 99  # all audio done but stage still running


def test_chunk_finished_without_history_starts_percent() -> None:
    clock = _Clock()
    p = tp.TranscribeProgress(1000, None, clock=clock)
    p.request_started(500)
    clock.t += 50
    assert p.percent() is None
    p.request_finished(500, 50.0)
    assert p.percent() == 50


def test_rate_from_diagnostics_and_median() -> None:
    base = {
        "whisper_model": "asr-a",
        "whisper_backend_base_url": "http://x",
        "first_pass_request_seconds": 30.0,
        "first_pass_audio_seconds": 300.0,
    }
    assert tp.rate_from_diagnostics(base, model="asr-a", base_url="http://x") == pytest.approx(0.1)
    assert tp.rate_from_diagnostics(base, model="asr-b", base_url="http://x") is None
    assert tp.rate_from_diagnostics(base, model="asr-a", base_url="http://y") is None
    assert tp.rate_from_diagnostics(
        {**base, "first_pass_audio_seconds": 0.0}, model="asr-a", base_url="http://x"
    ) is None
    assert tp.rate_from_diagnostics(
        {"whisper_model": "asr-a", "whisper_backend_base_url": "http://x"},
        model="asr-a", base_url="http://x",
    ) is None
    assert tp.median_rate([0.1, None, 0.3, 0.2]) == pytest.approx(0.2)
    assert tp.median_rate([None]) is None


# -------------------------------------------------------------------- ticker


@pytest.mark.asyncio
async def test_ticker_publishes_only_on_change_and_survives_errors() -> None:
    values: list[Any] = [None, 5, 5, RuntimeError("boom"), 7]
    published: list[int] = []

    class _P:
        def percent(self) -> int | None:
            v = values.pop(0) if values else 7
            if isinstance(v, Exception):
                raise v
            return v

    def publish(v: int) -> None:
        published.append(v)
        if v == 7:
            raise RuntimeError("publish failed")  # must not kill the ticker

    task = asyncio.create_task(tp.run_ticker(_P(), publish, interval=0))  # type: ignore[arg-type]
    await _wait_until(lambda: not values)
    await asyncio.sleep(0.01)
    assert not task.done()
    await tp.stop_ticker(task)
    assert task.cancelled()
    assert published == [5, 7]


@pytest.mark.asyncio
async def test_stop_ticker_never_raises_ticker_failure() -> None:
    async def bad() -> None:
        raise RuntimeError("x")

    task = asyncio.create_task(bad())
    await asyncio.sleep(0)
    await tp.stop_ticker(task)  # no raise


# ------------------------------------------------------- transcribe hookup


@pytest.mark.asyncio
async def test_call_whisper_records_first_pass_only(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_post(_path: Path, *, language: str | None = None) -> dict[str, Any]:
        return {"text": "hi"}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    diag = transcribe.TranscribeDiagnostics()
    calls: list[tuple[str, tuple[float, ...]]] = []

    class _Tracker:
        def request_started(self, a: float) -> None:
            calls.append(("start", (a,)))

        def request_finished(self, a: float, w: float) -> None:
            calls.append(("finish", (a,)))

    token = transcribe.progress_tracker.set(_Tracker())  # type: ignore[arg-type]
    try:
        lock = asyncio.Semaphore(1)
        await transcribe._call_whisper(
            lock, Path("x"), first_pass_audio_seconds=120.0, diagnostics=diag
        )
        await transcribe._call_whisper(lock, Path("x"))  # a recheck: not recorded
    finally:
        transcribe.progress_tracker.reset(token)
    assert calls == [("start", (120.0,)), ("finish", (120.0,))]
    assert diag.first_pass_audio_seconds == 120.0
    assert diag.first_pass_request_seconds >= 0.0


@pytest.mark.asyncio
async def test_overlapping_jobs_run_one_clock_and_teach_no_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gates = {"a": asyncio.Event(), "b": asyncio.Event()}

    async def fake_post(path: Path, *, language: str | None = None) -> dict[str, Any]:
        await gates[path.name].wait()
        return {"text": "hi"}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    monkeypatch.setattr(transcribe, "_global_whisper_lock", lambda: asyncio.Semaphore(2))
    calls: list[tuple[str, str]] = []
    walls: list[float] = []

    class _Tracker:
        def __init__(self, name: str) -> None:
            self.name = name

        def request_started(self, a: float) -> None:
            calls.append((self.name, "start"))

        def request_finished(self, a: float, w: float) -> None:
            calls.append((self.name, "finish"))
            walls.append(w)

    diag = transcribe.TranscribeDiagnostics()

    async def job(name: str) -> None:
        transcribe.progress_tracker.set(_Tracker(name))  # type: ignore[arg-type]
        await transcribe._call_whisper(
            asyncio.Semaphore(1), Path(name), first_pass_audio_seconds=60.0, diagnostics=diag
        )

    first = asyncio.create_task(job("a"))
    await asyncio.sleep(0)
    second = asyncio.create_task(job("b"))
    await asyncio.sleep(0.01)
    assert calls == [("a", "start")]  # b is queued behind a at the backend
    gates["a"].set()
    await first
    assert ("b", "start") in calls and ("b", "finish") not in calls
    gates["b"].set()
    await second
    assert calls[-1] == ("b", "finish")
    assert walls == [0.0, 0.0]
    assert diag.first_pass_audio_seconds == 0.0
    assert transcribe._first_pass_requests == []


@pytest.mark.asyncio
async def test_call_whisper_survives_broken_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_post(_path: Path, *, language: str | None = None) -> dict[str, Any]:
        return {"text": "ok"}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)

    class _Broken:
        def request_started(self, a: float) -> None:
            raise RuntimeError("x")

        def request_finished(self, a: float, w: float) -> None:
            raise RuntimeError("y")

    token = transcribe.progress_tracker.set(_Broken())  # type: ignore[arg-type]
    try:
        out = await transcribe._call_whisper(
            asyncio.Semaphore(1), Path("x"), first_pass_audio_seconds=10.0
        )
    finally:
        transcribe.progress_tracker.reset(token)
    assert out == {"text": "ok"}


# ------------------------------------------------------------------- broker


def test_broker_keeps_percent_until_stage_changes_or_job_ends() -> None:
    broker_mod.reset_broker()
    b = get_broker()
    b.publish("j", stage_event("transcribing"))
    assert get_stage_percent("j") is None
    b.publish("j", stage_event("transcribing", percent=42))
    assert get_stage_percent("j") == 42
    b.publish("j", stage_event("summarizing"))
    assert get_stage_percent("j") is None
    b.publish("j", stage_event("transcribing", percent=10))
    b.publish("j", {"type": "error", "error": "x"})
    assert get_stage_percent("j") is None
    assert "percent" not in stage_event("ready")
    broker_mod.reset_broker()


# ------------------------------------------------------------------- runner


class _RepoWithHistory(_FakeRepo):
    def __init__(self, jobs: dict[str, _FakeJob], history: Any) -> None:
        super().__init__(jobs)
        self._history = history

    def recent_transcribe_diagnostics(self) -> list[dict[str, Any]]:
        if isinstance(self._history, Exception):
            raise self._history
        return self._history


def _setup_runner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, transcribe_impl: Any
) -> Path:
    audio_file = tmp_path / "a.opus"
    audio_file.write_bytes(b"\x00" * 32)

    async def fake_download(**_kw: Any) -> tuple[Path, float | None]:
        return audio_file, 100.0

    async def fake_summarize(text: str, **_kw: Any):  # type: ignore[no-untyped-def]
        yield "## S\n\n[00:00] ok"

    async def fake_meta(**_kw: Any) -> dict[str, Any]:
        return {"title": "T", "language": "en", "extractor": "youtube"}

    cfg = runner_mod.get_config().whisper
    monkeypatch.setattr(cfg, "model", "asr-a", raising=False)
    monkeypatch.setattr(cfg, "base_url", "http://asr", raising=False)
    monkeypatch.setattr(runner_mod.youtube, "download_audio", fake_download)
    monkeypatch.setattr(runner_mod.youtube, "fetch_video_metadata", fake_meta)
    monkeypatch.setattr(runner_mod.llm_summary, "stream_summarize", fake_summarize)
    monkeypatch.setattr(runner_mod.transcribe, "transcribe_audio", transcribe_impl)
    monkeypatch.setattr(runner_mod, "_audio_dir", lambda: tmp_path)
    monkeypatch.setattr(tp, "TICK_SECONDS", 0.005)
    return audio_file


_HISTORY = [
    {  # other model: ignored
        "whisper_model": "asr-b", "whisper_backend_base_url": "http://asr",
        "first_pass_request_seconds": 1.0, "first_pass_audio_seconds": 1.0,
    },
    {
        "whisper_model": "asr-a", "whisper_backend_base_url": "http://asr",
        "first_pass_request_seconds": 0.1, "first_pass_audio_seconds": 100.0,
    },
]


async def _run_job(fake_repo: _FakeRepo) -> list[dict[str, Any]]:
    broker_mod.reset_broker()
    sub = get_event_broker().subscribe()
    q = WhisperQueue()
    await q.put(WhisperTask(job_id="job1", url="https://www.youtube.com/watch?v=xxxxxxxxxxx", cookies=[]))
    worker = asyncio.create_task(runner_mod.whisper_worker(q, fake_repo))
    await _wait_until(lambda: bool(fake_repo.done_calls or fake_repo.failed_calls))
    await asyncio.sleep(0.05)  # any late ticker event would land here
    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)
    events = []
    while not sub.empty():
        events.append(sub.get_nowait())
    return [e for e in events if e.get("type") == "stage"]


@pytest.mark.asyncio
async def test_runner_publishes_percent_and_nothing_after_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def fake_transcribe(audio_path: Path, *, total_duration: float | None, **_kw: Any):
        tracker = transcribe.progress_tracker.get()
        assert tracker is not None
        tracker.request_started(total_duration or 0)
        await asyncio.sleep(0.06)  # rate 0.001 -> ~60 audio-s of 100
        return transcribe.TranscribeResult(
            segments=[{"start": 0.0, "end": 5.0, "text": "Hi."}],
            language="en", duration_seconds=total_duration,
        )

    _setup_runner(monkeypatch, tmp_path, fake_transcribe)
    repo_ = _RepoWithHistory({"job1": _FakeJob(id="job1", url="u")}, _HISTORY)
    stages = await _run_job(repo_)
    percents = [e["percent"] for e in stages if e["stage"] == "transcribing" and "percent" in e]
    assert percents, stages
    assert percents == sorted(percents) and max(percents) <= 97
    last_tr = max(i for i, e in enumerate(stages) if e["stage"] == "transcribing")
    first_after = next(i for i, e in enumerate(stages) if e["stage"] in ("ready", "summarizing"))
    assert last_tr < first_after
    assert get_stage_percent("job1") is None
    assert transcribe.progress_tracker.get() is None
    broker_mod.reset_broker()


@pytest.mark.asyncio
async def test_runner_broken_history_and_failing_transcribe_stop_ticker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def failing(audio_path: Path, *, total_duration: float | None, **_kw: Any):
        transcribe.progress_tracker.get().request_started(50)  # type: ignore[union-attr]
        await asyncio.sleep(0.02)
        raise RuntimeError("asr down")

    _setup_runner(monkeypatch, tmp_path, failing)
    repo_ = _RepoWithHistory({"job1": _FakeJob(id="job1", url="u")}, RuntimeError("db"))
    stages = await _run_job(repo_)
    assert repo_.failed_calls
    # No history -> no percent, and nothing leaked.
    assert all("percent" not in e for e in stages)
    assert all(not t.get_coro().__qualname__.startswith("run_ticker")  # type: ignore[union-attr]
               for t in asyncio.all_tasks())
    broker_mod.reset_broker()


# --------------------------------------------------------------- repo / API


@pytest.fixture
def isolated_db(tmp_path: Path) -> Any:
    engine = init_engine(tmp_path / "progress.db")
    run_migrations(engine)
    broker_mod.reset_broker()
    try:
        yield engine
    finally:
        dispose_engine()
        broker_mod.reset_broker()


def test_repo_reads_recent_diagnostics_and_summary_carries_percent(isolated_db: Any) -> None:
    job = repo.create_job(url="https://example.test/a", kind="media")
    repo.mark_done(
        job.id, raw_text="x", summary_md="s", transcript_source="whisper",
        diagnostics_json=json.dumps(_HISTORY[1]),
    )
    other = repo.create_job(url="https://example.test/b", kind="media")
    out = repo.recent_transcribe_diagnostics()
    assert out == [_HISTORY[1]]

    get_broker().publish(other.id, stage_event("transcribing", percent=33))
    fetched = repo.get_job(other.id)
    assert fetched is not None
    assert repo.job_summary_dict(fetched)["progress_percent"] == 33

    from src.api.jobs import _to_summary

    assert _to_summary(fetched).progress_percent == 33
    done = repo.get_job(job.id)
    assert done is not None and _to_summary(done).progress_percent is None
