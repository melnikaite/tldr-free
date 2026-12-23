"""Pure helpers for short-request ASR and drift repair (no I/O).

Used by ``workers/transcribe.py`` for two opt-in features:

- ``whisper.request_seconds`` — plan where to cut a unit into short first-
  pass requests (``plan_request_windows``, fed by ffmpeg ``silencedetect``
  output parsed with ``parse_silencedetect``).
- ``whisper.repair_model`` — decide which segments drifted into English
  (``is_drifted``) using function words, not langdetect: segment-level
  langdetect is unreliable on short code-mixed lines such as "And then come
  erst the other stakeholder. This is not really senior management. Claro,
  braucht man...". Drift into languages OTHER than English is out of scope:
  the measured failure (Parakeet v3, which cannot be pinned to a language)
  is drift into English, and function-word tests for arbitrary language
  pairs would misfire on genuine quotes far more often.

Both features share ``spread_text``: backends without per-segment timings
(Qwen-ASR returns ONE segment spanning the whole request) get their text
spread over the window by sentence/clause, proportionally to characters —
measured 0.5 s median / 1.2 s p90 timing error for 15 s windows.
"""

from __future__ import annotations

import re
from typing import Any

# Cut-point search starts at this fraction of max request length after the
# previous cut: shorter requests waste overhead and give the model too
# little context; a pause earlier than this is ignored.
_MIN_CUT_FRACTION = 0.4
_MIN_TAIL_SECONDS = 1.0

_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*(-?[\d.]+)")


def parse_silencedetect(stderr: str, duration: float | None = None) -> list[tuple[float, float]]:
    """Parse ffmpeg ``silencedetect`` log lines into ``[(start, end), ...]``.
    A trailing silence without an end runs to ``duration`` (dropped if
    unknown)."""
    out: list[tuple[float, float]] = []
    open_start: float | None = None
    for line in stderr.splitlines():
        m = _SILENCE_START_RE.search(line)
        if m:
            open_start = max(0.0, float(m.group(1)))
            continue
        m = _SILENCE_END_RE.search(line)
        if m and open_start is not None:
            end = float(m.group(1))
            if end > open_start:
                out.append((open_start, end))
            open_start = None
    if open_start is not None and duration is not None and duration > open_start:
        out.append((open_start, duration))
    return out


def plan_request_windows(
    duration: float, max_seconds: float, silences: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Split ``[0, duration)`` into consecutive windows no longer than
    ``max_seconds``. Each cut lands at the middle of the LAST pause that
    overlaps ``(prev + 0.4*max, prev + max]`` (the pause clipped to that
    range first); with no pause there, a hard cut at ``prev + max``. With no
    silences at all this degrades to a fixed grid."""
    if duration <= 0:
        return []
    if max_seconds <= 0 or duration <= max_seconds:
        return [(0.0, duration)]
    pauses = sorted(silences)
    windows: list[tuple[float, float]] = []
    prev = 0.0
    while duration - prev > max_seconds:
        lo = prev + _MIN_CUT_FRACTION * max_seconds
        hi = prev + max_seconds
        cut = hi
        best: tuple[float, float] | None = None
        for s, e in pauses:
            cs, ce = max(s, lo), min(e, hi)
            if ce > cs and (best is None or cs >= best[0]):
                best = (cs, ce)
        if best is not None:
            cut = (best[0] + best[1]) / 2
        elif duration - hi < _MIN_TAIL_SECONDS:
            # Don't leave a sub-second scrap as its own request.
            cut = prev + (duration - prev) / 2
        windows.append((prev, cut))
        prev = cut
    windows.append((prev, duration))
    return windows


# --- text spreading -------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")
_LONG_SENTENCE_CHARS = 80
_MIN_PIECE_CHARS = 12


def _split_pieces(text: str) -> list[str]:
    pieces: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > _LONG_SENTENCE_CHARS:
            pieces.extend(p.strip() for p in _CLAUSE_SPLIT_RE.split(sentence) if p.strip())
        else:
            pieces.append(sentence)
    merged: list[str] = []
    for p in pieces:
        if merged and len(p) < _MIN_PIECE_CHARS:
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    if len(merged) > 1 and len(merged[0]) < _MIN_PIECE_CHARS:
        merged[1] = f"{merged[0]} {merged[1]}"
        merged.pop(0)
    return merged


def spread_text(text: str, start: float, end: float) -> list[dict[str, Any]]:
    """Spread ``text`` over ``[start, end]`` as one segment per sentence
    (long sentences split at clause punctuation), each piece's duration
    proportional to its character count."""
    pieces = _split_pieces(text)
    if not pieces:
        return []
    span = max(0.0, end - start)
    total = sum(len(p) for p in pieces)
    out: list[dict[str, Any]] = []
    t = start
    for i, p in enumerate(pieces):
        seg_end = end if i == len(pieces) - 1 else t + span * len(p) / total
        out.append({"start": round(t, 3), "end": round(seg_end, 3), "text": p})
        t = seg_end
    return out


def lacks_timings(segments: list[dict[str, Any]], window_len: float) -> bool:
    """True when a backend gave no usable per-segment timing for a window:
    nothing, or a single segment spanning (nearly) the whole window, or a
    zero-length one."""
    if not segments:
        return True
    if len(segments) > 1:
        return False
    seg = segments[0]
    length = float(seg.get("end", 0.0)) - float(seg.get("start", 0.0))
    return length <= 0 or length >= 0.8 * window_len


# --- drift detection ------------------------------------------------------

def _ws(text: str) -> frozenset[str]:
    return frozenset(text.split())


_WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
_LATIN_LETTER_RE = re.compile(r"[A-Za-zÀ-ɏ]")

_EN = _ws(
    "the and of to is are was were this that these those with for you we they "
    "it it's have has had be been not but what which there then so if on at by "
    "from an a in or do does did can will would should really just about our "
    "your my me he she i because also when how who don't i'm that's"
)

# Compact function-word sets for Latin-script languages. Only used to (a)
# count dominant-language hits and (b) exclude English words that are also
# function words of the dominant language ("in", "so", "was", "a", ...).
FUNCTION_WORDS: dict[str, frozenset[str]] = {
    "de": _ws(
        "der die das und ist nicht ich wir sie es ein eine einen einem dem den des "
        "mit auf für von zu auch aber oder wenn dass so was wie noch man sich im in "
        "an also hat haben sind war wird kann schon da dann jetzt mal ja nur bei aus "
        "nach um über wo weil diese dieser mehr sehr kein keine du er will"
    ),
    "fr": _ws(
        "le la les et est un une des du de que qui ne pas je nous vous il elle ils "
        "on ce cette dans pour avec sur au aux mais ou donc si comme plus très a "
        "en se son sa sont été être fait"
    ),
    "es": _ws(
        "el la los las y es un una de del que no en por para con se lo le su "
        "pero como más muy ya yo nosotros este esta eso son está hay a o si "
        "también cuando porque"
    ),
    "it": _ws(
        "il lo la i gli le e è un una di del della che non in per con si ma come "
        "più molto io noi questo questa sono ha anche se o a da al quando perché"
    ),
    "pt": _ws(
        "o a os as e é um uma de do da que não em no na por para com se mas como "
        "mais muito eu nós isso este esta são está tem também quando porque"
    ),
    "nl": _ws(
        "de het een en is niet ik wij we ze dat dit van in op met voor aan om maar "
        "ook als er zijn was heeft wordt kan nog dan wel al naar bij of zo"
    ),
    "pl": _ws(
        "i w na nie to jest się z do że co jak ale o po a jego tak już czy od za "
        "tylko są był być ja my ten ta"
    ),
    "cs": _ws(
        "a v na je to se že s z do o ale jak jsem jsme není by tak už i ten ta "
        "jsou byl být pro po"
    ),
    "tr": _ws(
        "ve bir bu da de ne için ile ama çok gibi daha var yok ben biz o şey "
        "olarak olan değil mi ki"
    ),
    "sv": _ws(
        "och att det i en ett är inte jag vi de som på med för av till men om så "
        "har den var kan också när"
    ),
    "da": _ws(
        "og at det i en et er ikke jeg vi de som på med for af til men om så har "
        "den var kan også når"
    ),
    "no": _ws(
        "og at det i en et er ikke jeg vi de som på med for av til men om så har "
        "den var kan også når"
    ),
}

# Dominant languages in a non-Latin script: drift = Latin letters outnumber
# the dominant script's letters (and >= 2 English hits).
NON_LATIN_LANGUAGES = _ws(
    "ru uk be bg sr mk el ar fa he hi bn zh ja ko th ka hy ur ta te"
)

_MIN_EN_HITS = 2


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def drift_supported(dominant: str | None) -> bool:
    """Whether ``is_drifted`` can judge text for this dominant language
    (``en`` itself: nothing to drift into)."""
    return dominant is not None and dominant != "en" and (
        dominant in FUNCTION_WORDS or dominant in NON_LATIN_LANGUAGES
    )


def is_drifted(text: str, dominant: str | None) -> bool:
    """Does ``text`` look like English while the transcript is in
    ``dominant``? Always False for unsupported dominant languages."""
    if not drift_supported(dominant):
        return False
    assert dominant is not None
    toks = words(text)
    if dominant in NON_LATIN_LANGUAGES:
        en_hits = sum(1 for w in toks if w in _EN)
        latin = len(_LATIN_LETTER_RE.findall(text))
        other = sum(1 for ch in text if ch.isalpha()) - latin
        return en_hits >= _MIN_EN_HITS and latin > other
    own = FUNCTION_WORDS[dominant]
    en_only = _EN - own
    en_hits = sum(1 for w in toks if w in en_only)
    own_hits = sum(1 for w in toks if w in own)
    return en_hits >= _MIN_EN_HITS and en_hits > own_hits


__all__ = [
    "FUNCTION_WORDS",
    "NON_LATIN_LANGUAGES",
    "drift_supported",
    "is_drifted",
    "lacks_timings",
    "parse_silencedetect",
    "plan_request_windows",
    "spread_text",
    "words",
]
