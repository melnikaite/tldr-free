"""Tests for the opt-in short first-pass requests (whisper.request_seconds)
and drift/gap repair (whisper.repair_model) in workers.transcribe."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.workers import asr_text, transcribe

GERMAN = "Wir haben das Projekt gestartet und es ist noch nicht fertig, aber wir sind dran."
DRIFTED = (
    "And then come erst the other stakeholder. This is not really senior "
    "management. Claro, braucht man das."
)


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch) -> Any:
    c = transcribe.get_config()
    monkeypatch.setattr(transcribe, "get_config", lambda: c)
    return c


class _Cuts(list[Path]):
    calls: list[tuple[float, float]]


@pytest.fixture
def cuts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[Path]:
    """Fake ffmpeg cutter: real temp files (to check cleanup), records cuts."""
    made = _Cuts()
    made.calls = calls = []

    def fake_cut(src: Path, start: float, duration: float) -> Path:
        d = Path(tempfile.mkdtemp(prefix="tldr-req-", dir=tmp_path))
        out = d / "req.wav"
        out.write_bytes(b"w")
        made.append(out)
        calls.append((round(start, 3), round(duration, 3)))
        return out

    monkeypatch.setattr(transcribe, "_cut_audio_wav", fake_cut)
    monkeypatch.setattr(transcribe, "_cut_audio_segment", lambda *a, **k: None)
    return made


def _audio(tmp_path: Path) -> Path:
    p = tmp_path / "a.opus"
    p.write_bytes(b"x" * 1024)
    return p


# --- pure helpers -----------------------------------------------------------


def test_plan_cuts_at_middle_of_last_pause() -> None:
    windows = asr_text.plan_request_windows(40.0, 15.0, [(3.0, 4.0), (10.0, 11.0), (12.0, 13.0)])
    # first cut: last pause within (6, 15] is 12-13 -> 12.5
    assert windows[0] == (0.0, 12.5)
    assert windows[-1][1] == 40.0
    assert all(e - s <= 15.0 + 1e-9 for s, e in windows)
    assert all(a[1] == b[0] for a, b in zip(windows, windows[1:], strict=False))


def test_plan_cuts_hard_cut_without_pause_and_short_unit() -> None:
    assert asr_text.plan_request_windows(40.0, 15.0, []) == [
        (0.0, 15.0), (15.0, 30.0), (30.0, 40.0),
    ]
    # pause before 0.4*max is ignored
    assert asr_text.plan_request_windows(20.0, 15.0, [(2.0, 3.0)])[0] == (0.0, 15.0)
    assert asr_text.plan_request_windows(10.0, 15.0, []) == [(0.0, 10.0)]


def test_parse_silencedetect() -> None:
    log = (
        "[silencedetect @ 0x1] silence_start: 1.5\n"
        "[silencedetect @ 0x1] silence_end: 2.25 | silence_duration: 0.75\n"
        "[silencedetect @ 0x1] silence_start: 9\n"
    )
    assert asr_text.parse_silencedetect(log, 10.0) == [(1.5, 2.25), (9.0, 10.0)]


def test_spread_text_proportional_by_characters() -> None:
    segs = asr_text.spread_text("Ganz kurz hier. Das ist ein deutlich längerer Satz, wirklich lang.", 10.0, 20.0)
    assert len(segs) == 2
    assert segs[0]["start"] == 10.0 and segs[-1]["end"] == 20.0
    assert segs[0]["end"] == segs[1]["start"]
    assert (segs[0]["end"] - 10.0) < (20.0 - segs[1]["start"])


def test_drift_detection_latin() -> None:
    assert asr_text.is_drifted(DRIFTED, "de")
    assert not asr_text.is_drifted(GERMAN, "de")
    # "in", "so", "was" are German too — not counted as English evidence
    assert not asr_text.is_drifted("Das war so in Ordnung, was?", "de")
    # dominant English / unknown language: never drift
    assert not asr_text.is_drifted(DRIFTED, "en")
    assert not asr_text.is_drifted(DRIFTED, "xx")
    assert not asr_text.is_drifted(DRIFTED, None)


def test_drift_detection_cyrillic() -> None:
    assert asr_text.is_drifted("This is the main point of the talk", "ru")
    assert not asr_text.is_drifted("Это главный момент нашего доклада, и это важно", "ru")
    # a single English term inside Russian is not drift
    assert not asr_text.is_drifted("Мы используем the framework в проекте каждый день", "ru")


# --- feature 1: short first-pass requests -----------------------------------


@pytest.mark.asyncio
async def test_off_by_default_sends_single_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any
) -> None:
    assert cfg.whisper.request_seconds == 0.0
    assert cfg.whisper.repair_model == ""
    audio = _audio(tmp_path)
    calls: list[tuple[Path, dict]] = []

    async def fake_post(path: Path, **kw: Any) -> dict:
        calls.append((path, kw))
        return {"segments": [{"start": 0.0, "end": 2.0, "text": "hi"}], "language": "en"}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    monkeypatch.setattr(
        transcribe, "_detect_silences", lambda *a: pytest.fail("no silencedetect when off")
    )
    result = await transcribe.transcribe_audio(audio, total_duration=None)
    assert calls == [(audio, {"language": None})]
    assert result.diagnostics is not None
    assert result.diagnostics.first_pass_requests == 0
    assert result.diagnostics.repair_stop_reason == ""


@pytest.mark.asyncio
async def test_short_requests_merged_with_offsets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: _Cuts
) -> None:
    monkeypatch.setattr(cfg.whisper, "request_seconds", 15.0)
    monkeypatch.setattr(transcribe, "_detect_silences", lambda *a: [(12.0, 13.0)])
    sent: list[str | None] = []

    async def fake_post(path: Path, *, language: str | None = None) -> dict:
        sent.append(language)
        n = len(sent)
        # second window: a segment overrunning the window end gets clamped
        return {
            "segments": [
                {"start": 1.0, "end": 3.0, "text": f"eins {n}"},
                {"start": 4.0, "end": 99.0, "text": f"zwei {n}"},
            ],
            "language": "de" if n == 1 else None,
        }

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    diag = transcribe.TranscribeDiagnostics()
    payload = await transcribe._first_pass_payload(
        asyncio.Semaphore(1), _audio(tmp_path), language="de", unit_duration=25.0,
        diagnostics=diag,
    )
    assert sent == ["de", "de"]
    segs = payload["segments"]
    assert [(s["start"], s["end"]) for s in segs] == [
        (1.0, 3.0), (4.0, 12.5), (13.5, 15.5), (16.5, 25.0),
    ]
    assert payload["language"] == "de"
    assert payload["duration"] == 25.0
    assert diag.first_pass_requests == 2 and diag.request_seconds == 15.0
    assert all(not p.exists() and not p.parent.exists() for p in cuts)


@pytest.mark.asyncio
async def test_language_majority_by_seconds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: _Cuts
) -> None:
    monkeypatch.setattr(cfg.whisper, "request_seconds", 15.0)
    monkeypatch.setattr(transcribe, "_detect_silences", lambda *a: None)  # -> fixed grid
    langs = iter(["en", "de", "de", None])

    async def fake_post(path: Path, *, language: str | None = None) -> dict:
        assert language is None  # unpinned stays auto-detect
        return {"text": "Hallo zusammen.", "language": next(langs)}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    payload = await transcribe._first_pass_payload(
        asyncio.Semaphore(1), _audio(tmp_path), language=None, unit_duration=50.0,
        diagnostics=None,
    )
    assert payload["language"] == "de"
    # text-only responses are spread over their window
    assert [s["start"] for s in payload["segments"]] == [0.0, 15.0, 30.0, 45.0]


@pytest.mark.asyncio
async def test_no_language_reported_gives_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: _Cuts
) -> None:
    monkeypatch.setattr(cfg.whisper, "request_seconds", 15.0)
    monkeypatch.setattr(transcribe, "_detect_silences", lambda *a: [])

    async def fake_post(path: Path, **_k: Any) -> dict:
        return {"text": "Hallo."}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    payload = await transcribe._first_pass_payload(
        asyncio.Semaphore(1), _audio(tmp_path), language=None, unit_duration=20.0,
        diagnostics=None,
    )
    assert payload["language"] is None


@pytest.mark.asyncio
async def test_http_error_propagates_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: _Cuts
) -> None:
    monkeypatch.setattr(cfg.whisper, "request_seconds", 15.0)
    monkeypatch.setattr(transcribe, "_detect_silences", lambda *a: [])
    n = 0

    async def fake_post(path: Path, **_k: Any) -> dict:
        nonlocal n
        n += 1
        if n == 2:
            req = httpx.Request("POST", "http://x")
            raise httpx.HTTPStatusError("boom", request=req, response=httpx.Response(500, request=req))
        return {"text": "Hallo."}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    with pytest.raises(httpx.HTTPStatusError):
        await transcribe._first_pass_payload(
            asyncio.Semaphore(1), _audio(tmp_path), language=None, unit_duration=40.0,
            diagnostics=None,
        )
    assert len(cuts) == 2
    assert all(not p.exists() and not p.parent.exists() for p in cuts)


@pytest.mark.asyncio
async def test_no_ffmpeg_degrades_to_single_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any
) -> None:
    monkeypatch.setattr(cfg.whisper, "request_seconds", 15.0)
    monkeypatch.setattr(transcribe, "_detect_silences", lambda *a: None)
    monkeypatch.setattr(transcribe, "_cut_audio_wav", lambda *a: None)
    audio = _audio(tmp_path)
    calls: list[Path] = []

    async def fake_post(path: Path, **_k: Any) -> dict:
        calls.append(path)
        return {"segments": [{"start": 0.0, "end": 1.0, "text": "x"}]}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    await transcribe._first_pass_payload(
        asyncio.Semaphore(1), audio, language=None, unit_duration=40.0, diagnostics=None,
    )
    assert calls == [audio]


# --- feature 2: repair -------------------------------------------------------


def _segs(*items: tuple[float, float, str]) -> list[dict[str, Any]]:
    return [{"start": s, "end": e, "text": t} for s, e, t in items]


async def _repair(
    segments: list[dict[str, Any]],
    tmp_path: Path,
    *,
    duration: float = 30.0,
    language: str | None = "de",
    missing: float = 0.0,
    diag: transcribe.TranscribeDiagnostics | None = None,
) -> tuple[list[dict[str, Any]], float, transcribe.TranscribeDiagnostics]:
    d = diag or transcribe.TranscribeDiagnostics()
    out, miss = await transcribe._repair_transcript(
        segments, audio_path=_audio(tmp_path), duration=duration, missing_seconds=missing,
        metadata_language=language, per_job_lock=asyncio.Semaphore(1), diagnostics=d,
    )
    return out, miss, d


@pytest.fixture
def repair_on(monkeypatch: pytest.MonkeyPatch, cfg: Any) -> Any:
    monkeypatch.setattr(cfg.whisper, "repair_model", "qwen-asr")
    monkeypatch.setattr(cfg.whisper, "vad_model", "")
    return cfg


def _fake_repair_post(monkeypatch: pytest.MonkeyPatch, text: str) -> list[dict]:
    calls: list[dict] = []

    async def fake_post(path: Path, **kw: Any) -> dict:
        calls.append(kw)
        return {"segments": [{"start": 0.0, "end": 99.0, "text": text}]}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    return calls


@pytest.mark.asyncio
async def test_repair_accepted_replaces_drifted_segment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    calls = _fake_repair_post(
        monkeypatch, "Und dann kommen erst die anderen Stakeholder. Das ist nicht wirklich "
        "das Senior Management. Klar, braucht man das."
    )
    original = _segs((0.0, 5.0, GERMAN), (5.0, 12.0, DRIFTED), (12.0, 30.0, GERMAN))
    original[0]["low_confidence"] = True
    out, _, d = await _repair(original, tmp_path)
    # No language hint: with one, Qwen translates genuine English into it.
    assert calls == [{"language": None, "model": "qwen-asr", "timeout": 120.0}]
    assert cuts.calls == [(4.8, 7.4)]
    assert out[0] == original[0]  # untouched segment keeps its other keys
    assert out[-1] == original[2]
    middle = out[1:-1]
    assert all(5.0 <= s["start"] <= s["end"] <= 12.0 for s in middle)
    assert "Stakeholder" in middle[0]["text"]
    assert d.repair_windows_asked == 1 and d.repair_windows_accepted == 1
    assert d.repair_stop_reason == "completed"
    assert all(not p.exists() for p in cuts)


@pytest.mark.asyncio
async def test_repair_rejected_keeps_original_genuine_english(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    english = "This is what we did and it is the best thing for the team."
    _fake_repair_post(monkeypatch, english)  # repair model also says English
    original = _segs((0.0, 5.0, GERMAN), (5.0, 12.0, english), (12.0, 30.0, GERMAN))
    out, _, d = await _repair(original, tmp_path)
    assert out == original
    assert d.repair_windows_asked == 1 and d.repair_windows_accepted == 0


@pytest.mark.asyncio
async def test_repair_rejects_implausibly_short_and_loops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    original = _segs((0.0, 5.0, GERMAN), (5.0, 12.0, DRIFTED), (12.0, 30.0, GERMAN))
    _fake_repair_post(monkeypatch, "Und dann.")
    out, _, _ = await _repair(original, tmp_path)
    assert out == original
    _fake_repair_post(monkeypatch, " ".join(["Das ist ja gut so."] * 30))
    out, _, _ = await _repair(original, tmp_path)
    assert out == original


@pytest.mark.asyncio
async def test_repair_english_dominant_does_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    calls = _fake_repair_post(monkeypatch, "x")
    original = _segs((0.0, 5.0, DRIFTED), (5.0, 30.0, DRIFTED))
    out, _, d = await _repair(original, tmp_path, language="en")
    assert out == original and calls == []
    assert d.repair_stop_reason == "nothing_to_repair"


@pytest.mark.asyncio
async def test_repair_dominant_language_from_full_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    calls = _fake_repair_post(monkeypatch, "Und dann kommen erst die anderen Stakeholder dazu.")
    original = _segs((0.0, 10.0, GERMAN), (10.0, 14.0, DRIFTED), (14.0, 30.0, GERMAN + " " + GERMAN))
    _, _, d = await _repair(original, tmp_path, language=None)
    assert d.repair_dominant_language == "de"
    assert calls and calls[0]["language"] is None


@pytest.mark.asyncio
async def test_gap_filled_only_with_vad_speech(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    original = _segs((0.0, 5.0, GERMAN), (10.0, 15.0, GERMAN), (20.0, 30.0, GERMAN))
    # VAD off -> gaps untouched, no request
    calls = _fake_repair_post(monkeypatch, "Hier wird gesprochen und das ist gut.")
    out, _, _ = await _repair(original, tmp_path)
    assert out == original and calls == []

    monkeypatch.setattr(repair_on.whisper, "vad_model", "silero")

    async def fake_vad(path: Path, windows: list[tuple[float, float]]) -> dict:
        # speech in 5-10, silence in 15-20
        return {w: (4.0 if w == (5.0, 10.0) else 0.0) for w in windows}

    monkeypatch.setattr(transcribe.vad, "speech_seconds", fake_vad)
    diag = transcribe.TranscribeDiagnostics()
    diag.record_missing_span(unit="whole", start=5.0, end=10.0)
    diag.record_missing_span(unit="whole", start=15.0, end=20.0)
    out, missing, d = await _repair(original, tmp_path, missing=10.0, diag=diag)
    assert len(calls) == 1
    filled = [s for s in out if s not in original]
    assert filled and all(5.0 <= s["start"] <= s["end"] <= 10.0 for s in filled)
    assert missing == pytest.approx(5.0)
    assert d.missing_spans == [{"unit": "whole", "window_start": 15.0, "window_end": 20.0}]
    assert d.missing_span_count == 1


@pytest.mark.asyncio
async def test_vad_unavailable_no_gap_filling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    monkeypatch.setattr(repair_on.whisper, "vad_model", "silero")

    async def fake_vad(path: Path, windows: list[tuple[float, float]]) -> None:
        return None

    monkeypatch.setattr(transcribe.vad, "speech_seconds", fake_vad)
    calls = _fake_repair_post(monkeypatch, "Hier wird gesprochen.")
    original = _segs((0.0, 5.0, GERMAN), (10.0, 30.0, GERMAN))
    out, _, _ = await _repair(original, tmp_path)
    assert out == original and calls == []


@pytest.mark.asyncio
async def test_repair_model_missing_keeps_original_and_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    n = 0

    async def fake_post(path: Path, **_k: Any) -> dict:
        nonlocal n
        n += 1
        req = httpx.Request("POST", "http://x")
        raise httpx.HTTPStatusError("404", request=req, response=httpx.Response(404, request=req))

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    original = _segs(
        (0.0, 5.0, DRIFTED), (5.0, 20.0, GERMAN), (20.0, 25.0, DRIFTED),
        (25.0, 40.0, GERMAN), (40.0, 45.0, DRIFTED), (45.0, 60.0, GERMAN),
    )
    out, _, d = await _repair(original, tmp_path, duration=60.0)
    assert out == original
    assert n == 2
    assert d.repair_stop_reason == "http_failures"
    assert all(not p.exists() for p in cuts)


@pytest.mark.asyncio
async def test_repair_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    monkeypatch.setattr(repair_on.whisper, "repair_max_seconds", 7.0)
    calls = _fake_repair_post(monkeypatch, "Und dann kommen erst die anderen Stakeholder.")
    original = _segs(
        (0.0, 5.0, DRIFTED), (5.0, 20.0, GERMAN), (20.0, 25.0, DRIFTED), (25.0, 40.0, GERMAN),
    )
    _, _, d = await _repair(original, tmp_path, duration=40.0)
    assert len(calls) == 1
    assert d.repair_stop_reason == "budget"
    assert d.repair_seconds_asked == 5.0


def test_repair_windows_merge_and_split() -> None:
    segs = _segs(
        (0.0, 4.0, "d1"), (5.0, 9.0, "d2"), (9.5, 14.0, "d3"), (14.0, 18.0, "good"),
        (18.0, 22.0, "d4"),
    )
    elements, _ = transcribe._timeline_elements(segs, 22.0, {0, 1, 2, 4})
    windows = transcribe._repair_windows(elements, 10.0)
    # d1+d2 merged across a 1 s gap; d3 split off at a segment start (>10 s);
    # the good segment breaks the run before d4.
    assert [(w.start, w.end, w.seg_indices) for w in windows] == [
        (0.0, 9.0, [0, 1]), (9.5, 14.0, [2]), (18.0, 22.0, [4]),
    ]


@pytest.mark.asyncio
async def test_transcribe_audio_runs_repair_and_records_diagnostics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    async def fake_post(path: Path, **kw: Any) -> dict:
        if kw.get("model") == "qwen-asr":
            return {"text": "Und dann kommen erst die anderen Stakeholder dazu."}
        return {"segments": _segs((0.0, 10.0, GERMAN), (10.0, 14.0, DRIFTED), (14.0, 20.0, GERMAN))}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    result = await transcribe.transcribe_audio(
        _audio(tmp_path), total_duration=None, metadata_language="de"
    )
    assert result.diagnostics is not None
    assert result.diagnostics.repair_model == "qwen-asr"
    assert result.diagnostics.repair_windows_accepted == 1
    assert any("Stakeholder" in s["text"] for s in result.segments)
    assert not any("senior" in s["text"] for s in result.segments)


@pytest.mark.asyncio
async def test_repair_without_room_puts_originals_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    _fake_repair_post(monkeypatch, "Und dann kommen erst die anderen Stakeholder, das ist nicht so "
                                   "wirklich das Senior Management und das braucht man auch.")
    # The first segment overlaps the whole drifted one.
    original = _segs((0.0, 20.0, GERMAN), (5.0, 12.0, DRIFTED), (20.0, 30.0, GERMAN))
    out, _, d = await _repair(original, tmp_path)
    assert d.repair_windows_accepted == 1
    assert out == original


@pytest.mark.asyncio
async def test_english_speech_fills_a_confirmed_gap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repair_on: Any, cuts: _Cuts
) -> None:
    async def speech(path: Path, windows: list[tuple[float, float]]) -> dict:
        return {w: w[1] - w[0] for w in windows}

    monkeypatch.setattr(repair_on.whisper, "vad_model", "vad")
    monkeypatch.setattr(transcribe.vad, "speech_seconds", speech)
    english = "This is what we did and it is the best thing for the team."
    _fake_repair_post(monkeypatch, english)
    out, _, _ = await _repair(_segs((0.0, 10.0, GERMAN), (18.0, 30.0, GERMAN)), tmp_path)
    assert english in [s["text"] for s in out]


@pytest.mark.asyncio
async def test_short_requests_cover_the_real_file_not_the_claimed_duration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: _Cuts
) -> None:
    monkeypatch.setattr(cfg.whisper, "request_seconds", 10.0)
    monkeypatch.setattr(transcribe, "_probe_duration", lambda p: 29.0)
    monkeypatch.setattr(transcribe, "_detect_silences", lambda p, d: None)
    _fake_repair_post(monkeypatch, GERMAN)
    await transcribe._first_pass_payload(
        asyncio.Semaphore(1), _audio(tmp_path), language=None, unit_duration=20.0, diagnostics=None,
    )
    assert cuts.calls == [(0.0, 10.0), (10.0, 10.0), (20.0, 9.0)]


def test_plan_leaves_no_subsecond_tail() -> None:
    assert asr_text.plan_request_windows(15.2, 15.0, []) == [(0.0, 7.6), (7.6, 15.2)]
