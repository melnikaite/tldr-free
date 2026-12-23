"""Tests for the opt-in second-model comparison (whisper.compare_model):
pure helpers in workers.asr_compare and transcribe._compare_transcript."""

from __future__ import annotations

import asyncio
import copy
import tempfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.llm import client as llm_client
from src.workers import asr_compare as ac
from src.workers import transcribe


def _segs(*items: tuple[float, float, str]) -> list[dict[str, Any]]:
    return [{"start": s, "end": e, "text": t} for s, e, t in items]


def _window(segs: list[dict[str, Any]]) -> tuple[list[ac.Token], ac.Window]:
    tokens = ac.tokenize_segments(segs)
    wins = ac.plan_windows(segs, tokens, skip=set(), max_window=15.0)
    assert len(wins) == 1
    return tokens, wins[0]


# --- pure helpers -----------------------------------------------------------


def test_plan_windows_breaks_at_gaps_skip_and_length() -> None:
    segs = _segs(
        (0.0, 4.0, "eins zwei"), (4.5, 9.0, "drei vier"),  # joined
        (13.0, 16.0, "fünf"),  # gap >= 3 s breaks
        (16.0, 18.0, "sechs"),  # skipped (repaired) breaks
        (18.0, 20.0, "sieben"),
        (20.0, 21.0, "  ... "),  # no words: breaks
        (21.0, 45.0, "lang"),  # single long segment <= 30 s: own window
        (45.0, 80.0, "zu lang"),  # > 30 s: left out
    )
    tokens = ac.tokenize_segments(segs)
    wins = ac.plan_windows(segs, tokens, skip={3}, max_window=15.0)
    assert [w.seg_indices for w in wins] == [[0, 1], [2], [4], [6]]
    assert (wins[0].tok_start, wins[0].tok_end) == (0, 4)


def test_plan_windows_splits_at_max_window() -> None:
    segs = _segs((0.0, 8.0, "a b"), (8.0, 16.0, "c d"), (16.0, 20.0, "e"))
    tokens = ac.tokenize_segments(segs)
    wins = ac.plan_windows(segs, tokens, skip=set(), max_window=15.0)
    assert [w.seg_indices for w in wins] == [[0], [1, 2]]


def test_case_and_punctuation_only_differences_give_no_spots() -> None:
    tokens, win = _window(_segs((0.0, 5.0, "Das ist, ein Test.")))
    reply = ac.reply_tokens("das ist ein test - ")
    assert ac.find_spots(win, tokens, reply) == []
    # split compound: equal when joined without spaces
    tokens, win = _window(_segs((0.0, 5.0, "wir lesen das Handbuch heute")))
    assert ac.find_spots(win, tokens, ac.reply_tokens("wir lesen das Hand buch heute")) == []


def test_insert_and_delete_ignored() -> None:
    tokens, win = _window(_segs((0.0, 5.0, "eins zwei drei vier fünf")))
    assert ac.find_spots(win, tokens, ac.reply_tokens("eins zwei extra drei vier fünf")) == []
    assert ac.find_spots(win, tokens, ac.reply_tokens("eins zwei vier fünf")) == []


def test_replace_spot_and_size_limits() -> None:
    tokens, win = _window(_segs((0.0, 5.0, "eins zwei drei vier fünf")))
    spots = ac.find_spots(win, tokens, ac.reply_tokens("eins zwei Drachen vier fünf"))
    assert spots == [ac.Spot(2, 3, ("Drachen",))]
    # 1 original word vs 7 new (> 3*1+3) -> skipped
    long_reply = "eins zwei a b c d e f g vier fünf"
    assert ac.find_spots(win, tokens, ac.reply_tokens(long_reply)) == []


def test_edge_hunk_with_more_words_skipped() -> None:
    tokens, win = _window(_segs((0.0, 5.0, "eins zwei drei vier fünf")))
    # first word replaced by two words: the pad may have added a neighbour
    assert ac.find_spots(win, tokens, ac.reply_tokens("und Eis zwei drei vier fünf")) == []
    # same count at the edge is fine
    assert ac.find_spots(win, tokens, ac.reply_tokens("Eis zwei drei vier fünf")) == [
        ac.Spot(0, 1, ("Eis",))
    ]


def test_reject_reasons() -> None:
    orig = [ac.normalize(w) for w in GERMAN_A.split(" ")]
    assert ac.reject_reason("", orig, "de") == "empty"
    assert ac.reject_reason(" ... ", orig, "de") == "empty"
    loop = " ".join(["und dann ging es weiter"] * 20)
    assert ac.reject_reason(loop, orig, "de") == "repetition_loop"
    drift = "we have started the project and it is not finished yet but we are on it"
    assert ac.reject_reason(drift, orig, "de") == "drifted"
    assert ac.reject_reason("wir haben", orig, "de") == "word_ratio"
    assert ac.reject_reason(" ".join(orig * 3), orig, "de") == "word_ratio"
    other = "morgen kommt ein ganz anderer satz über katzen hunde vögel"
    assert ac.reject_reason(other, orig, "de") == "dissimilar"
    assert ac.reject_reason("wir haben das Projekt gestartet und es ist noch nicht fertich", orig, "de") is None


def test_prompt_and_parse() -> None:
    segs = _segs((0.0, 5.0, "a b c d e X f g h i j"))
    tokens = ac.tokenize_segments(segs)
    spot = ac.Spot(5, 6, ("Y",))
    p = ac.build_prompt(spot, tokens, second_first=False)
    assert "A: b c d e [X] f g h i\nB: b c d e [Y] f g h i\n" in p
    assert p.endswith("Answer with A or B only.")
    assert "A: b c d e [Y]" in ac.build_prompt(spot, tokens, second_first=True)
    assert ac.parse_answer("**B**") == "B"
    assert ac.parse_answer(" A.") == "A"
    assert ac.parse_answer("Both") is None
    assert ac.parse_answer("") is None


def test_apply_across_segments_keeps_rest_byte_identical() -> None:
    segs = _segs((0.0, 2.0, "  eins  zwei drei,"), (2.0, 4.0, "vier fünf  sechs "))
    segs[0]["low_confidence"] = True
    before = copy.deepcopy(segs)
    tokens = ac.tokenize_segments(segs)
    spot = ac.Spot(1, 5, ("Z1", "Z2", "Z3", "Z4", "Z5", "Z6"))  # zwei drei | vier fünf
    out, n = ac.apply_spots(segs, tokens, [spot])
    assert n == 1
    assert out[0] == {"start": 0.0, "end": 2.0, "text": "  eins  Z1 Z2 Z3", "low_confidence": True}
    assert out[1]["text"] == "Z4 Z5 Z6  sechs "
    assert segs == before  # input not mutated


def test_apply_never_empties_a_segment() -> None:
    segs = _segs((0.0, 2.0, "eins zwei"), (2.0, 4.0, "drei"))
    tokens = ac.tokenize_segments(segs)
    out, n = ac.apply_spots(segs, tokens, [ac.Spot(1, 3, ("Zwerg",))])
    assert n == 0 and out == segs


# --- orchestrator -----------------------------------------------------------

GERMAN_A = "wir haben das Projekt gestartet und es ist noch nicht fertig"
GERMAN_B = "wir haben das Projekt gestartet und es ist noch nicht fertig aber bald"


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch) -> Any:
    c = transcribe.get_config()
    monkeypatch.setattr(transcribe, "get_config", lambda: c)
    monkeypatch.setattr(c.whisper, "compare_model", "second-asr")
    monkeypatch.setattr(c.whisper, "request_seconds", 0.0)
    monkeypatch.setattr(c.whisper, "compare_max_seconds", 7200.0)
    return c


@pytest.fixture
def cuts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[Path]:
    made: list[Path] = []

    def fake_cut(src: Path, start: float, duration: float) -> Path:
        d = Path(tempfile.mkdtemp(prefix="tldr-req-", dir=tmp_path))
        out = d / "req.wav"
        out.write_bytes(b"w")
        made.append(out)
        return out

    monkeypatch.setattr(transcribe, "_cut_audio_wav", fake_cut)
    return made


class _Log(list[str]):
    pass


def _fake_asr(monkeypatch: pytest.MonkeyPatch, replies: list[Any], log: _Log) -> list[dict]:
    calls: list[dict] = []
    it = iter(replies)

    async def fake_post(path: Path, **kw: Any) -> dict:
        calls.append(kw)
        log.append("asr")
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return {"text": r}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    return calls


def _fake_llm(monkeypatch: pytest.MonkeyPatch, judge: Any, log: _Log) -> list[str]:
    prompts: list[str] = []

    async def fake_complete(prompt: str, **kw: Any) -> str:
        assert kw == {"max_tokens": 8, "temperature": 0.0, "respect_pause": False}
        prompts.append(prompt)
        log.append("llm")
        return str(judge(prompt))

    monkeypatch.setattr(llm_client, "complete", fake_complete)
    return prompts


def _prefers(word: str):  # a consistent judge: picks whichever option holds ``word``
    def judge(prompt: str) -> str:
        line_a = prompt.split("\n")[1]
        return "A" if f"[{word}]" in line_a else "B"
    return judge


async def _compare(
    segs: list[dict[str, Any]], tmp_path: Path, *, repaired: set[int] | None = None,
) -> tuple[list[dict[str, Any]], transcribe.TranscribeDiagnostics]:
    d = transcribe.TranscribeDiagnostics()
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"x")
    out = await transcribe._compare_transcript(
        segs, repaired=repaired or set(), audio_path=audio, duration=None,
        metadata_language="de", per_job_lock=asyncio.Semaphore(1), diagnostics=d,
    )
    return out, d


TWO = _segs((0.0, 5.0, GERMAN_A), (10.0, 15.0, GERMAN_B))
REPLY_A = GERMAN_A.replace("Projekt", "Objekt")
REPLY_B = GERMAN_B.replace("fertig", "ferdig")


@pytest.mark.asyncio
async def test_accepted_replacement_and_phases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: list[Path]
) -> None:
    log = _Log()
    calls = _fake_asr(monkeypatch, [REPLY_A, REPLY_B], log)
    _fake_llm(monkeypatch, _prefers("Objekt"), log)
    before = copy.deepcopy(TWO)
    out, d = await _compare(TWO, tmp_path)
    assert calls == [{"language": None, "model": "second-asr", "timeout": 120.0}] * 2
    # spot 2: this judge says B in both orders (no preference) -> kept
    assert log == ["asr", "asr", "llm", "llm", "llm", "llm"]  # ASR phase first
    assert out[0]["text"] == REPLY_A
    assert out[1] == TWO[1]
    assert before == TWO
    assert (d.compare_windows_asked, d.compare_windows_used, d.compare_spots_found) == (2, 2, 2)
    assert (d.compare_spots_judged, d.compare_spots_replaced) == (2, 1)
    assert d.compare_stop_reason == "completed"
    assert all(not p.exists() for p in cuts)
    dumped = repr(d.__dict__)
    for w in ("Projekt", "Objekt", "fertig", "ferdig", "wir"):
        assert w not in dumped


@pytest.mark.parametrize("answer", ["A", "B"])
@pytest.mark.asyncio
async def test_order_dependent_judge_changes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: list[Path], answer: str
) -> None:
    log = _Log()
    _fake_asr(monkeypatch, [REPLY_A, REPLY_B], log)
    _fake_llm(monkeypatch, lambda _p: answer, log)
    out, d = await _compare(TWO, tmp_path)
    assert out == TWO
    assert d.compare_spots_replaced == 0


@pytest.mark.asyncio
async def test_repaired_segments_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: list[Path]
) -> None:
    log = _Log()
    _fake_asr(monkeypatch, [REPLY_B], log)
    _fake_llm(monkeypatch, _prefers("ferdig"), log)
    out, d = await _compare(TWO, tmp_path, repaired={0})
    assert d.compare_windows_asked == 1
    assert out[0] is TWO[0]
    assert out[1]["text"] == REPLY_B


@pytest.mark.asyncio
async def test_budget_stops_asr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: list[Path]
) -> None:
    monkeypatch.setattr(cfg.whisper, "compare_max_seconds", 6.0)
    log = _Log()
    _fake_asr(monkeypatch, [REPLY_A], log)
    _fake_llm(monkeypatch, _prefers("Objekt"), log)
    out, d = await _compare(TWO, tmp_path)
    assert d.compare_windows_asked == 1 and d.compare_stop_reason == "budget"
    assert out[0]["text"] == REPLY_A  # what was gathered is still judged


@pytest.mark.asyncio
async def test_asr_failures_keep_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: list[Path]
) -> None:
    log = _Log()
    err = httpx.ConnectError("down")
    _fake_asr(monkeypatch, [err, err], log)
    _fake_llm(monkeypatch, _prefers("Objekt"), log)
    out, d = await _compare(TWO, tmp_path)
    assert out == TWO and d.compare_stop_reason == "http_failures"
    assert "llm" not in log


@pytest.mark.asyncio
async def test_llm_failures_keep_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: list[Path]
) -> None:
    log = _Log()
    _fake_asr(monkeypatch, [REPLY_A, REPLY_B], log)

    def boom(_p: str) -> str:
        raise RuntimeError("llm down")

    _fake_llm(monkeypatch, boom, log)
    out, d = await _compare(TWO, tmp_path)
    assert out == TWO and d.compare_stop_reason == "llm_failures"


@pytest.mark.asyncio
async def test_unparsable_answers_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: list[Path]
) -> None:
    words = GERMAN_A.split()
    # 6 spots in one window: every other word changed
    reply = " ".join(w + "x" if i % 2 else w for i, w in enumerate(words))
    log = _Log()
    _fake_asr(monkeypatch, [reply], log)
    prompts = _fake_llm(monkeypatch, lambda _p: "<think>", log)
    out, d = await _compare(_segs((0.0, 5.0, GERMAN_A)), tmp_path)
    assert d.compare_spots_found >= 5
    assert len(prompts) == 5 and d.compare_stop_reason == "unparsable_answers"
    assert out[0]["text"] == GERMAN_A


@pytest.mark.asyncio
async def test_rejected_window_not_judged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: list[Path]
) -> None:
    log = _Log()
    _fake_asr(monkeypatch, ["", "ganz anderer Satz über Katzen und Hunde heute morgen"], log)
    prompts = _fake_llm(monkeypatch, _prefers("x"), log)
    out, d = await _compare(TWO, tmp_path)
    assert out == TWO and prompts == []
    assert d.compare_windows_asked == 2 and d.compare_windows_used == 0


@pytest.mark.asyncio
async def test_no_space_language_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: list[Path]
) -> None:
    log = _Log()
    _fake_asr(monkeypatch, [], log)
    d = transcribe.TranscribeDiagnostics()
    out = await transcribe._compare_transcript(
        TWO, repaired=set(), audio_path=tmp_path / "a", duration=None,
        metadata_language="ja", per_job_lock=asyncio.Semaphore(1), diagnostics=d,
    )
    assert out is TWO and log == [] and d.compare_stop_reason == "unsupported_language"


@pytest.mark.asyncio
async def test_off_by_default_no_extra_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    c = transcribe.get_config()
    monkeypatch.setattr(transcribe, "get_config", lambda: c)
    assert c.whisper.compare_model == ""
    monkeypatch.setattr(c.whisper, "repair_model", "")
    calls: list[dict] = []

    async def fake_post(path: Path, **kw: Any) -> dict:
        calls.append(kw)
        return {"segments": TWO, "language": "de"}

    async def no_llm(*_a: Any, **_k: Any) -> str:
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    monkeypatch.setattr(llm_client, "complete", no_llm)
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"x" * 1024)
    result = await transcribe.transcribe_audio(audio, total_duration=None)
    assert all("model" not in kw for kw in calls)
    assert result.diagnostics is not None
    assert result.diagnostics.compare_model is None
    assert result.diagnostics.compare_stop_reason == ""


@pytest.mark.asyncio
async def test_transcribe_audio_runs_compare(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Any, cuts: list[Path]
) -> None:
    monkeypatch.setattr(cfg.whisper, "repair_model", "")

    async def fake_post(path: Path, **kw: Any) -> dict:
        if kw.get("model") == "second-asr":
            return {"text": REPLY_A}
        return {"segments": _segs((0.0, 5.0, GERMAN_A)), "language": "de"}

    monkeypatch.setattr(transcribe, "_post_audio", fake_post)
    _fake_llm(monkeypatch, _prefers("Objekt"), _Log())
    audio = tmp_path / "a.opus"
    audio.write_bytes(b"x" * 1024)
    result = await transcribe.transcribe_audio(audio, total_duration=None, metadata_language="de")
    assert result.segments[0]["text"] == REPLY_A
    assert result.diagnostics is not None
    assert result.diagnostics.compare_spots_replaced == 1
