"""Pure helpers for the opt-in second-model comparison (whisper.compare_model).

A second ASR model re-hears the recording window by window; its words are
diffed against the first transcript and every differing spot (``replace``
hunks only) is put to the LLM twice, with the options swapped. The second
model's words win only if the LLM picked them both times — asking once is
order-dependent and breaks correct words. MEASURED (30 min German, Parakeet
vs qwen3-1.7b-crispasr, judge qwen3-vl-8b): on 57 hand-labelled spots 24 of
30 wrong ones were fixed and 0 of 27 right ones broken. Only substitutions
were measured, so pure insertions/deletions are never applied, and gaps are
never filled (the second model invents dialogue on silence).

No I/O here; the orchestrator is ``transcribe._compare_transcript``.
"""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass
from typing import Any

from src.workers import asr_text

MAX_GAP_SECONDS = 3.0
DEFAULT_WINDOW_SECONDS = 15.0
MAX_SINGLE_SEGMENT_SECONDS = 30.0
MIN_WORD_RATIO = 0.4
MAX_WORD_RATIO = 2.5
MIN_SIMILARITY = 0.3
CONTEXT_WORDS = 4
# Dominant languages written without spaces: whitespace tokens are not words.
NO_SPACE_LANGUAGES = frozenset({"zh", "ja", "th"})

PROMPT = (
    "Two speech recognisers heard the words in [brackets] differently in the same recording.\n"
    "A: {left} [{a}] {right}\n"
    "B: {left} [{b}] {right}\n"
    "Which version is a real, meaningful phrase in the language of the surrounding text "
    "and fits the context? Answer with A or B only."
)

_TOKEN_RE = re.compile(r"\S+")
_NON_WORD_RE = re.compile(r"\W+")
_ANSWER_RE = re.compile(r"^\W*([AB])\b")


def normalize(token: str) -> str:
    return _NON_WORD_RE.sub("", token.casefold())


@dataclass(frozen=True)
class Token:
    """One original word: which segment, its char span there, raw + norm."""

    seg: int
    start: int
    end: int
    raw: str
    norm: str


@dataclass
class Window:
    start: float
    end: float
    seg_indices: list[int]
    tok_start: int = 0  # global token range [tok_start, tok_end)
    tok_end: int = 0


@dataclass(frozen=True)
class Spot:
    """One differing spot: original global tokens [g_start, g_end) vs new words."""

    g_start: int
    g_end: int
    new_words: tuple[str, ...]


def tokenize_segments(segments: list[dict[str, Any]]) -> list[Token]:
    """Whitespace tokens of all segments in order; tokens that normalize to
    nothing (bare punctuation, dashes) are left out."""
    out: list[Token] = []
    for i, seg in enumerate(segments):
        text = str(seg.get("text") or "")
        for m in _TOKEN_RE.finditer(text):
            norm = normalize(m.group())
            if norm:
                out.append(Token(i, m.start(), m.end(), m.group(), norm))
    return out


def reply_tokens(text: str) -> list[tuple[str, str]]:
    """``(raw, norm)`` for each whitespace token of a reply, empty norms dropped."""
    out: list[tuple[str, str]] = []
    for m in _TOKEN_RE.finditer(text):
        norm = normalize(m.group())
        if norm:
            out.append((m.group(), norm))
    return out


def plan_windows(
    segments: list[dict[str, Any]],
    tokens: list[Token],
    *,
    skip: set[int],
    max_window: float,
) -> list[Window]:
    """Consecutive segments with words, each window <= ``max_window`` and
    broken at gaps >= 3 s and at ``skip``ped segments. A single segment
    longer than ``max_window`` gets its own window up to 30 s; longer ones
    are left out. ``segments`` must be sorted by start."""
    first_tok: dict[int, int] = {}
    last_tok: dict[int, int] = {}
    for k, t in enumerate(tokens):
        first_tok.setdefault(t.seg, k)
        last_tok[t.seg] = k + 1

    windows: list[Window] = []
    cur: list[int] = []
    cur_start = cur_end = 0.0

    def close() -> None:
        if cur:
            windows.append(
                Window(cur_start, cur_end, list(cur), first_tok[cur[0]], last_tok[cur[-1]])
            )
        cur.clear()

    for i, seg in enumerate(segments):
        start = float(seg.get("start") or 0.0)
        end = max(start, float(seg.get("end") or start))
        if i in skip or i not in first_tok:
            close()
            continue
        if end - start > max_window:
            close()
            if end - start <= MAX_SINGLE_SEGMENT_SECONDS:
                windows.append(Window(start, end, [i], first_tok[i], last_tok[i]))
            continue
        if cur and (start - cur_end >= MAX_GAP_SECONDS or end - cur_start > max_window):
            close()
        if not cur:
            cur_start = start
            cur_end = end
        cur.append(i)
        cur_end = max(cur_end, end)
    close()
    return windows


def reject_reason(
    reply: str, original_norms: list[str], dominant: str | None
) -> str | None:
    """Why a whole window's reply is unusable (closed set), or None."""
    from src.llm.degeneration import find_loop

    norms = [n for _, n in reply_tokens(reply)]
    if not norms:
        return "empty"
    if find_loop(reply) is not None:
        return "repetition_loop"
    original_text = " ".join(original_norms)
    if asr_text.is_drifted(reply, dominant) and not asr_text.is_drifted(original_text, dominant):
        return "drifted"
    n = len(original_norms)
    if not (MIN_WORD_RATIO * n <= len(norms) <= MAX_WORD_RATIO * n):
        return "word_ratio"
    sim = difflib.SequenceMatcher(None, original_norms, norms, autojunk=False).ratio()
    if sim < MIN_SIMILARITY:
        return "dissimilar"
    return None


def find_spots(
    window: Window, tokens: list[Token], reply: list[tuple[str, str]]
) -> list[Spot]:
    """``replace`` hunks between the window's original words and the reply,
    filtered (see module docstring of the feature in .claude/workers.md)."""
    orig = [t.norm for t in tokens[window.tok_start:window.tok_end]]
    new = [n for _, n in reply]
    spots: list[Spot] = []
    matcher = difflib.SequenceMatcher(None, orig, new, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op != "replace":
            continue
        n, m = i2 - i1, j2 - j1
        if "".join(orig[i1:i2]) == "".join(new[j1:j2]):
            continue
        if m > 3 * n + 3 or m < n / 3:
            continue
        # The 0.2 s pad can pull in a neighbour's word at the window edge.
        if (i1 == 0 or i2 == len(orig)) and m > n:
            continue
        spots.append(
            Spot(
                window.tok_start + i1,
                window.tok_start + i2,
                tuple(raw for raw, _ in reply[j1:j2]),
            )
        )
    return spots


def build_prompt(spot: Spot, tokens: list[Token], *, second_first: bool) -> str:
    left = " ".join(t.raw for t in tokens[max(0, spot.g_start - CONTEXT_WORDS):spot.g_start])
    right = " ".join(t.raw for t in tokens[spot.g_end:spot.g_end + CONTEXT_WORDS])
    original = " ".join(t.raw for t in tokens[spot.g_start:spot.g_end])
    second = " ".join(spot.new_words)
    a, b = (second, original) if second_first else (original, second)
    return PROMPT.format(left=left, right=right, a=a, b=b)


def parse_answer(text: str) -> str | None:
    m = _ANSWER_RE.match(text.strip())
    return m.group(1) if m else None


def _distribute(counts: list[int], m: int) -> list[int] | None:
    """Split ``m`` words over segments proportionally to ``counts``, at least
    one each; None if impossible."""
    k = len(counts)
    if m < k:
        return None
    total = sum(counts)
    ideal = [m * c / total for c in counts]
    alloc = [max(1, math.floor(x)) for x in ideal]
    while sum(alloc) > m:
        j = max((j for j in range(k) if alloc[j] > 1), key=lambda j: alloc[j] - ideal[j])
        alloc[j] -= 1
    while sum(alloc) < m:
        j = max(range(k), key=lambda j: ideal[j] - alloc[j])
        alloc[j] += 1
    return alloc


def apply_spots(
    segments: list[dict[str, Any]], tokens: list[Token], spots: list[Spot]
) -> tuple[list[dict[str, Any]], int]:
    """New segment list with the accepted spots applied; returns
    ``(segments, applied_count)``. Only ``text`` changes; the input is not
    mutated; text outside the spots stays byte-identical."""
    # seg index -> list of (char_start, char_end, replacement)
    edits: dict[int, list[tuple[int, int, str]]] = {}
    applied = 0
    for spot in spots:
        span = tokens[spot.g_start:spot.g_end]
        segs: list[int] = []
        for t in span:
            if not segs or segs[-1] != t.seg:
                segs.append(t.seg)
        counts = [sum(1 for t in span if t.seg == s) for s in segs]
        alloc = _distribute(counts, len(spot.new_words))
        if alloc is None:
            continue
        pos = 0
        for s, c in zip(segs, alloc, strict=True):
            mine = [t for t in span if t.seg == s]
            words = spot.new_words[pos:pos + c]
            pos += c
            edits.setdefault(s, []).append((mine[0].start, mine[-1].end, " ".join(words)))
        applied += 1
    out: list[dict[str, Any]] = []
    for i, seg in enumerate(segments):
        if i not in edits:
            out.append(seg)
            continue
        text = str(seg.get("text") or "")
        for a, b, repl in sorted(edits[i], reverse=True):
            text = text[:a] + repl + text[b:]
        out.append({**seg, "text": text})
    return out, applied


__all__ = [
    "NO_SPACE_LANGUAGES",
    "Spot",
    "Token",
    "Window",
    "apply_spots",
    "build_prompt",
    "find_spots",
    "normalize",
    "parse_answer",
    "plan_windows",
    "reject_reason",
    "reply_tokens",
    "tokenize_segments",
]
