"""Build the optional ``prompt`` (topic context) for context-aware ASR models.

VibeVoice-ASR / Qwen3-ASR use it to spell names and terms right. Pure and
best-effort: any odd input yields ``None`` rather than an exception.
"""

from __future__ import annotations

import re

MAX_CONTEXT_CHARS = 600

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_TIMECODE_RE = re.compile(r"^\s*[\[(]?\d{1,2}(?::\d{2}){1,2}[\])]?\s*(?:[-–—:|.]\s*)?")
_HASHTAG_RE = re.compile(r"#(\w)")
_WS_RE = re.compile(r"\s+")


def _clean_line(line: str) -> str | None:
    original = line.strip()
    if not original:
        return None
    line = _TIMECODE_RE.sub("", original)
    without_links = _EMAIL_RE.sub(" ", _URL_RE.sub(" ", line))
    removed = len(line) - len(without_links)
    line = _HASHTAG_RE.sub(r"\1", without_links)
    line = _WS_RE.sub(" ", line).strip()
    if not any(ch.isalnum() for ch in line):
        return None
    # "Instagram: https://..." — the link was most of the line: pure noise.
    if removed and removed >= len(line):
        return None
    return line


def _cap(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = max(cut.rfind(" "), cut.rfind("\n"))
    if space > 0:
        cut = cut[:space]
    return cut.rstrip(" ,;:-–—")


def build_context_prompt(title: object, description: object) -> str | None:
    """Title first, then the cleaned description; capped at MAX_CONTEXT_CHARS."""
    lines: list[str] = []
    seen: set[str] = set()
    if isinstance(title, str):
        clean_title = _WS_RE.sub(" ", title).strip()
        if clean_title and any(ch.isalnum() for ch in clean_title):
            lines.append(clean_title)
            seen.add(clean_title.casefold())
    if isinstance(description, str):
        for raw in description.splitlines():
            line = _clean_line(raw)
            if line is None or line.casefold() in seen:
                continue
            seen.add(line.casefold())
            lines.append(line)
    if not lines:
        return None
    text = _cap("\n".join(lines), MAX_CONTEXT_CHARS).strip()
    return text or None
