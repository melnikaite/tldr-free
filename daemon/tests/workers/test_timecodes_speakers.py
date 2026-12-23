"""Speaker-labelled transcript rendering (timecodes.build_speaker_marked_text)."""

from __future__ import annotations

from src.workers.timecodes import (
    build_marked_text,
    build_speaker_marked_text,
    parse_speaker_names,
    speaker_display_name,
    strip_transcript_tail_noise,
)


def test_lines_never_mix_speakers() -> None:
    segs = [
        {"start": 0.0, "end": 2.0, "text": "Hello and", "speaker": 0},
        {"start": 2.0, "end": 4.0, "text": "welcome.", "speaker": 0},
        {"start": 4.0, "end": 6.0, "text": "Thanks for", "speaker": 1},
        {"start": 6.5, "end": 8.0, "text": "having me.", "speaker": 1},
        {"start": 9.0, "end": 9.5, "text": "[Music]"},
        {"start": 10.2, "end": 12.0, "text": "So, first question.", "speaker": 0},
    ]
    out = build_speaker_marked_text(segs, 30, {"0": "Alice"})
    assert out == (
        "[00:00] Alice: Hello and welcome.\n"
        "[00:04] Speaker 2: Thanks for having me.\n"
        "[00:09] [Music]\n"
        "[00:10] Alice: So, first question.\n"
    )


def test_use_hours_is_global() -> None:
    segs = [
        {"start": 5.0, "end": 6.0, "text": "Early.", "speaker": 0},
        {"start": 3700.0, "end": 3701.0, "text": "Late.", "speaker": 1},
    ]
    out = build_speaker_marked_text(segs, 30)
    assert out.splitlines()[0] == "[0:00:05] Speaker 1: Early."
    assert out.splitlines()[1] == "[1:01:40] Speaker 2: Late."


def test_unlabelled_matches_build_marked_text() -> None:
    segs = [{"start": 0.0, "end": 1.0, "text": "One. Two."}, {"start": 40.0, "text": "Three"}]
    assert build_speaker_marked_text(segs, 30) == build_marked_text(segs, 30)


def test_tail_noise_still_stripped() -> None:
    text = "[00:00] Speaker 1: Real content.\n[00:10] Speaker 2: Thanks for watching!\n"
    assert strip_transcript_tail_noise(text) == "[00:00] Speaker 1: Real content.\n"


def test_names_helpers() -> None:
    assert speaker_display_name(2) == "Speaker 3"
    assert speaker_display_name(0, {"0": "Ann"}) == "Ann"
    assert parse_speaker_names('{"0": "Ann", "1": 5}') == {"0": "Ann"}
    assert parse_speaker_names("not json") == {}
    assert parse_speaker_names(None) == {}
