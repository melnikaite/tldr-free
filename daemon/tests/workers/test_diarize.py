"""Speaker diarization: HTTP wrapper (never fails the job) + assignment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from src.workers import diarize
from src.workers.diarize import Turn, assign_speakers


def _seg(start: float, end: float, text: str = "Hello there.") -> dict[str, Any]:
    return {"start": start, "end": end, "text": text}


def _enable(monkeypatch: pytest.MonkeyPatch, **overrides: object) -> Any:
    cfg = diarize.get_config()
    monkeypatch.setattr(cfg.whisper, "diarization_model", "diar")
    for key, value in overrides.items():
        monkeypatch.setattr(cfg.whisper, key, value)
    monkeypatch.setattr(diarize, "get_config", lambda: cfg)
    return cfg


def _mock_http(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    real = httpx.AsyncClient
    monkeypatch.setattr(
        diarize.httpx, "AsyncClient",
        lambda **k: real(transport=httpx.MockTransport(handler), **k),
    )


# --- assignment -----------------------------------------------------------


def test_largest_overlap_wins() -> None:
    turns = [Turn(0, 3, "A"), Turn(3, 10, "B")]
    out = assign_speakers([_seg(0, 2), _seg(2, 9)], turns)
    assert out is not None
    assert [s["speaker"] for s in out] == [0, 1]


def test_renumbered_by_first_appearance() -> None:
    turns = [Turn(0, 5, "SPEAKER_07"), Turn(5, 10, "SPEAKER_00")]
    out = assign_speakers([_seg(0, 4), _seg(6, 9), _seg(1, 2)], turns)
    assert out is not None
    assert [s["speaker"] for s in out] == [0, 1, 0]


def test_gap_uses_nearest_turn_within_two_seconds() -> None:
    turns = [Turn(0, 5, "A"), Turn(20, 30, "B")]
    out = assign_speakers([_seg(0, 4), _seg(6, 7), _seg(18.5, 19.5)], turns)
    assert out is not None
    assert [s["speaker"] for s in out] == [0, 0, 1]


def test_far_gap_falls_back_to_previous_speaker_for_speech_only() -> None:
    turns = [Turn(0, 5, "A"), Turn(5, 10, "B")]
    segs = [_seg(6, 9), _seg(40, 42, "More words."), _seg(50, 52, "[Music]"), _seg(0, 4)]
    out = assign_speakers(segs, turns)
    assert out is not None
    assert out[1]["speaker"] == out[0]["speaker"]
    assert "speaker" not in out[2]


def test_annotation_gets_no_speaker_even_inside_a_turn() -> None:
    turns = [Turn(0, 5, "A"), Turn(5, 10, "B")]
    out = assign_speakers([_seg(0, 4), _seg(5, 9, "(laughs)"), _seg(6, 9)], turns)
    assert out is not None
    assert "speaker" not in out[1]
    assert out[2]["speaker"] == 1


def test_zero_length_segment_inside_a_turn() -> None:
    turns = [Turn(0, 5, "A"), Turn(5, 10, "B")]
    out = assign_speakers([_seg(0, 4), _seg(7, 7)], turns)
    assert out is not None
    assert [s["speaker"] for s in out] == [0, 1]


def test_single_speaker_attaches_nothing() -> None:
    turns = [Turn(0, 5, "A"), Turn(5, 10, "B")]
    assert assign_speakers([_seg(0, 4), _seg(1, 3)], turns) is None
    assert assign_speakers([_seg(0, 4)], []) is None


def test_input_segments_not_mutated() -> None:
    segs = [_seg(0, 4), _seg(6, 9)]
    assign_speakers(segs, [Turn(0, 5, "A"), Turn(5, 10, "B")])
    assert all("speaker" not in s for s in segs)


# --- HTTP -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_off_makes_no_request(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = diarize.get_config()
    monkeypatch.setattr(cfg.whisper, "diarization_model", "")
    monkeypatch.setattr(diarize, "get_config", lambda: cfg)
    _mock_http(monkeypatch, lambda req: pytest.fail("no HTTP when off"))
    assert await diarize.diarize(tmp_path / "a.opus", 10.0) == []


@pytest.mark.asyncio
async def test_parses_reply(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _enable(monkeypatch)
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"\x00" * 64)
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={
            "task": "diarize", "num_speakers": 2,
            "segments": [
                {"id": 0, "speaker": "SPEAKER_00", "label": "0", "start": 0.0, "end": 5.4},
                {"id": 1, "speaker": "SPEAKER_01", "label": "1", "start": 5.4, "end": 7.0},
                {"id": 2, "speaker": "SPEAKER_01", "start": "bad", "end": 1},
            ],
        })

    _mock_http(monkeypatch, handler)
    turns = await diarize.diarize(audio, 10.0)
    assert turns == [Turn(0.0, 5.4, "SPEAKER_00"), Turn(5.4, 7.0, "SPEAKER_01")]
    assert seen[0].url.path.endswith("/audio/diarization")
    assert b'name="model"' in seen[0].content and b"diar" in seen[0].content


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 413, 500])
async def test_http_failure_returns_no_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: int
) -> None:
    _enable(monkeypatch)
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"\x00" * 64)
    _mock_http(monkeypatch, lambda req: httpx.Response(status))
    assert await diarize.diarize(audio, 10.0) == []


@pytest.mark.asyncio
async def test_connection_error_returns_no_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _enable(monkeypatch)
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"\x00" * 64)

    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=req)

    _mock_http(monkeypatch, handler)
    assert await diarize.diarize(audio, 10.0) == []


@pytest.mark.asyncio
async def test_oversized_file_is_reencoded_then_cleaned_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _enable(monkeypatch, max_upload_mb=1)
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"\x00" * (2 * 1024 * 1024))
    small_dir = tmp_path / "shrunk"
    small_dir.mkdir()
    small = small_dir / "diarize.opus"
    small.write_bytes(b"\x01" * 10)
    shrink_args: list[Any] = []

    def fake_shrink(path: Path, duration: float, max_bytes: int) -> Path:
        shrink_args.append((path, duration, max_bytes))
        return small

    monkeypatch.setattr(diarize, "_shrink_to_fit", fake_shrink)
    sent: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(len(req.content))
        return httpx.Response(200, json={"segments": []})

    _mock_http(monkeypatch, handler)
    assert await diarize.diarize(audio, 600.0) == []
    assert shrink_args == [(audio, 600.0, 1024 * 1024)]
    assert sent and sent[0] < 1024
    assert not small_dir.exists()
    assert audio.exists()


@pytest.mark.asyncio
async def test_oversized_file_that_cannot_fit_is_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _enable(monkeypatch, max_upload_mb=1)
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"\x00" * (2 * 1024 * 1024))
    monkeypatch.setattr(diarize, "_shrink_to_fit", lambda *a: None)
    _mock_http(monkeypatch, lambda req: pytest.fail("no HTTP when it can't fit"))
    assert await diarize.diarize(audio, 36000.0) == []


def test_shrink_refuses_below_floor_bitrate(tmp_path: Path) -> None:
    # 1 MiB over 10 h needs < 12 kbps: skipped without running ffmpeg.
    assert diarize._shrink_to_fit(tmp_path / "a.opus", 36000.0, 1024 * 1024) is None
