"""Approximate percent for the ``transcribing`` stage.

The ASR backend returns a whole request's result at the end (even with
``stream=true``), and one request usually covers up to
``whisper.max_chunk_seconds`` of audio, so there is no real mid-request
progress. This module ESTIMATES it:

    percent = (audio seconds of finished first-pass requests
               + elapsed time in the running request / rate) / total audio

where ``rate`` is wall-seconds per audio-second — this job's own measured
rate once one request has finished, otherwise the median of recent jobs
with the same whisper model + base_url (persisted in
``TranscribeDiagnostics.first_pass_*``). No rate and nothing finished →
no percent at all: backends differ by ~50x, so a default rate would lie.

The published percent never decreases, an in-request estimate slows down
near the end of its request and never reaches it (speed varies with GPU
load, so an overrun keeps creeping instead of freezing), and the total is
capped at 99 while the stage runs.

Pure apart from an injectable clock, so it's testable without sleeping.
``run_ticker`` is the async loop runner.py wraps around transcription.
"""

from __future__ import annotations

import asyncio
import logging
import math
import statistics
import time
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

log = logging.getLogger(__name__)

# Within a request the estimate is linear up to the knee, then approaches
# the cap asymptotically: only the request's real completion passes the cap.
_IN_REQUEST_KNEE = 0.80
_IN_REQUEST_CAP = 0.98
_MAX_PERCENT = 99
# How many recent comparable jobs feed the history median.
HISTORY_JOBS = 5
# How often the ticker re-checks the estimate (runner.py; tests shrink it).
TICK_SECONDS = 1.0


def rate_from_diagnostics(diag: dict[str, Any], *, model: str, base_url: str) -> float | None:
    """Wall-seconds per audio-second recorded in one job's diagnostics, or
    None if it was another model/backend or has no first-pass timing."""
    if diag.get("whisper_model") != model or diag.get("whisper_backend_base_url") != base_url:
        return None
    wall = diag.get("first_pass_request_seconds")
    audio = diag.get("first_pass_audio_seconds")
    if not isinstance(wall, (int, float)) or not isinstance(audio, (int, float)):
        return None
    if wall <= 0 or audio <= 0:
        return None
    return float(wall) / float(audio)


def ease_fraction(fraction: float) -> float:
    """Map elapsed/expected time of a request to the shown fraction."""
    if fraction <= _IN_REQUEST_KNEE:
        return max(0.0, fraction)
    room = _IN_REQUEST_CAP - _IN_REQUEST_KNEE
    return _IN_REQUEST_KNEE + room * (1 - math.exp(-(fraction - _IN_REQUEST_KNEE) / room))


def median_rate(rates: Iterable[float | None]) -> float | None:
    valid = [r for r in rates if r is not None and r > 0]
    return statistics.median(valid) if valid else None


class TranscribeProgress:
    """Tracks first-pass requests of one ``transcribe_audio`` call."""

    def __init__(
        self,
        total_seconds: float | None,
        history_rate: float | None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._total = total_seconds if total_seconds and total_seconds > 0 else None
        self._history_rate = history_rate if history_rate and history_rate > 0 else None
        self._clock = clock
        self._done_audio = 0.0
        self._job_wall = 0.0
        self._job_audio = 0.0
        self._current: tuple[float, float] | None = None  # (started_at, audio_seconds)
        self._last: int | None = None

    def request_started(self, audio_seconds: float) -> None:
        self._current = (self._clock(), max(0.0, audio_seconds))

    def request_finished(self, audio_seconds: float, wall_seconds: float) -> None:
        """``wall_seconds`` <= 0 = time not representative, don't learn from it."""
        self._current = None
        audio = max(0.0, audio_seconds)
        self._done_audio += audio
        if audio > 0 and wall_seconds > 0:
            self._job_wall += wall_seconds
            self._job_audio += audio

    def request_failed(self) -> None:
        self._current = None

    def rate(self) -> float | None:
        if self._job_audio > 0:
            return self._job_wall / self._job_audio
        return self._history_rate

    def percent(self) -> int | None:
        if self._total is None:
            return None
        rate = self.rate()
        in_request = 0.0
        if self._current is not None and rate is not None:
            started, audio = self._current
            elapsed = max(0.0, self._clock() - started)
            if audio > 0:
                in_request = audio * ease_fraction(elapsed / (rate * audio))
        if rate is None and self._done_audio <= 0:
            return self._last
        raw = (self._done_audio + in_request) / self._total * 100
        value = max(0, min(_MAX_PERCENT, int(raw)))
        if self._last is not None:
            value = max(value, self._last)
        self._last = value
        return value


async def run_ticker(
    progress: TranscribeProgress,
    publish: Callable[[int], None],
    *,
    interval: float = 1.0,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
) -> None:
    """Publish ``progress.percent()`` whenever its integer value changes.
    Runs until cancelled; any error in an iteration is logged and swallowed
    so it can never break the transcription it decorates."""
    last: int | None = None
    while True:
        try:
            value = progress.percent()
            if value is not None and value != last:
                last = value
                publish(value)
        except Exception:  # noqa: BLE001 — progress is cosmetic
            log.warning("transcribe progress: tick failed", exc_info=True)
        await sleep(interval)


async def stop_ticker(task: asyncio.Task[None]) -> None:
    """Cancel the ticker and wait for it to finish. Never raises the
    ticker's own outcome; the caller's own cancellation still propagates."""
    task.cancel()
    await asyncio.wait([task])
