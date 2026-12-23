"""Optional speaker diarization via LocalAI's ``POST /v1/audio/diarization``.

    async def diarize(audio_path, duration) -> list[Turn]
    def assign_speakers(segments, turns) -> list[dict] | None

Off by default (``whisper.diarization_model == ""``). The whole file goes
out in ONE request: speaker labels are only consistent within a request.
A file above ``whisper.max_upload_mb`` is re-encoded to low-bitrate mono
opus first. Every failure logs a warning and yields no turns; it must
never fail the job.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from src.config import get_config
from src.workers.transcribe import _ffmpeg_bin, _global_whisper_lock, _is_confirmed_silence

log = logging.getLogger(__name__)

# Fraction of max_upload_mb to aim for (multipart overhead, rounding).
_UPLOAD_HEADROOM = 0.9
_MIN_KBPS = 12
_MAX_KBPS = 32
# Measured: 30 min of audio takes 20-40 s.
_MIN_TIMEOUT_SECONDS = 120.0
_TIMEOUT_PER_AUDIO_SECOND = 0.25
# A segment with no overlapping turn takes the nearest turn within this gap.
_NEAREST_TURN_SECONDS = 2.0


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    label: str


def _parse_turns(payload: Any) -> list[Turn]:
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise ValueError("diarize: response missing a 'segments' list")
    turns: list[Turn] = []
    for seg in payload["segments"]:
        if not isinstance(seg, dict):
            continue
        label = seg.get("speaker", seg.get("label"))
        try:
            start, end = float(seg["start"]), float(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if label is None or end < start:
            continue
        turns.append(Turn(start=start, end=end, label=str(label)))
    return turns


def _shrink_to_fit(audio_path: Path, duration: float, max_bytes: int) -> Path | None:
    """Re-encode the whole file to mono opus small enough to upload, in a
    fresh temp dir the caller removes. ``None`` if it can't fit."""
    if duration <= 0:
        return None
    kbps = int(max_bytes * _UPLOAD_HEADROOM * 8 / duration / 1000)
    kbps = min(kbps, _MAX_KBPS)
    if kbps < _MIN_KBPS:
        return None
    ffmpeg = _ffmpeg_bin("ffmpeg")
    if not ffmpeg:
        return None
    tmp_dir = Path(tempfile.mkdtemp(prefix="tldr-diarize-", dir=audio_path.parent))
    out = tmp_dir / "diarize.opus"
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error", "-i", str(audio_path),
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libopus",
                "-b:a", f"{kbps}k", str(out),
            ],
            check=True, capture_output=True,
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        log.warning("diarize: re-encode failed (%s)", exc)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return None
    if not out.is_file() or out.stat().st_size > max_bytes:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return None
    return out


async def _post(audio_path: Path, duration: float) -> list[Turn]:
    cfg = get_config().whisper
    url = f"{cfg.base_url.rstrip('/')}/audio/diarization"
    headers = {"Authorization": f"Bearer {cfg.effective_api_key}"}
    timeout = max(_MIN_TIMEOUT_SECONDS, duration * _TIMEOUT_PER_AUDIO_SECOND)
    with audio_path.open("rb") as fh:
        files = {"file": (audio_path.name, fh, "application/octet-stream")}
        data = {"model": cfg.diarization_model, "response_format": "json"}
        async with _global_whisper_lock(), httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(url, headers=headers, data=data, files=files)
            r.raise_for_status()
            return _parse_turns(r.json())


async def diarize(audio_path: Path, duration: float | None) -> list[Turn]:
    """Who spoke when, for the whole file. ``[]`` when off or on any failure."""
    cfg = get_config().whisper
    if not cfg.diarization_model:
        return []
    upload: Path | None = audio_path
    try:
        max_bytes = max(1, cfg.max_upload_mb) * 1024 * 1024
        if audio_path.stat().st_size > max_bytes:
            upload = await asyncio.to_thread(
                _shrink_to_fit, audio_path, duration or 0.0, max_bytes
            )
        if upload is None:
            log.warning("diarize: %s too large to upload; skipping", audio_path.name)
            return []
        turns = await _post(upload, duration or 0.0)
        log.info("diarize: %d turn(s), %d label(s)", len(turns), len({t.label for t in turns}))
        return turns
    except Exception as exc:  # never fail the job
        log.warning("diarize: failed (%s: %s); transcript stays unlabelled",
                    type(exc).__name__, exc)
        return []
    finally:
        if upload is not None and upload != audio_path:
            with contextlib.suppress(OSError):
                shutil.rmtree(upload.parent, ignore_errors=True)


def _num(seg: dict[str, Any], key: str, default: float) -> float:
    try:
        return float(seg.get(key, default))
    except (TypeError, ValueError):
        return default


def _label_for(start: float, end: float, turns: list[Turn]) -> str | None:
    best: str | None = None
    best_overlap = 0.0
    for t in turns:
        ov = min(end, t.end) - max(start, t.start)
        if ov > best_overlap:
            best, best_overlap = t.label, ov
    if best is not None:
        return best
    nearest: str | None = None
    nearest_gap = _NEAREST_TURN_SECONDS
    for t in turns:
        gap = max(t.start - end, start - t.end, 0.0)
        if gap <= nearest_gap:
            nearest, nearest_gap = t.label, gap
    return nearest


def assign_speakers(
    segments: list[dict[str, Any]], turns: list[Turn]
) -> list[dict[str, Any]] | None:
    """Copy of ``segments`` with ``"speaker": int`` (0,1,2… by first
    appearance), or ``None`` when fewer than 2 speakers result."""
    if not segments or not turns:
        return None
    labels: list[str | None] = []
    prev: str | None = None
    for seg in segments:
        if _is_confirmed_silence([seg]):
            labels.append(None)
            continue
        start = _num(seg, "start", 0.0)
        end = max(start, _num(seg, "end", start))
        label = _label_for(start, end, turns) or prev
        labels.append(label)
        prev = label
    order = {
        lbl: i for i, lbl in enumerate(dict.fromkeys(lbl for lbl in labels if lbl is not None))
    }
    if len(order) < 2:
        return None
    out: list[dict[str, Any]] = []
    for seg, label in zip(segments, labels, strict=True):
        new = dict(seg)
        new.pop("speaker", None)
        if label is not None:
            new["speaker"] = order[label]
        out.append(new)
    return out


__all__ = ["Turn", "assign_speakers", "diarize"]
