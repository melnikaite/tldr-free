"""Streaming summarization (single-pass / map-reduce).

    async def stream_summarize(text, *, title, output_language)
            -> AsyncIterator[str]
        Single-pass when the input fits under config.llm.single_pass_token_limit:
        yields tokens directly from the LLM. Otherwise falls back to map-reduce:
        runs the map phase silently (chunks summarised one at a time, since
        ``llm.client`` serialises every LLM call to spare the local mlx-server)
        and then streams the final reduce phase. Preserves [MM:SS] markers
        in the input.

Trust but verify, not trust: single-pass is only taken when
``count_tokens(chunk) < threshold``, never merely "len(chunks) == 1" — a
lone chunk isn't proof it fits. Same idea on the reduce side:
``_fold_partials`` checks the partials' joined size against that same
threshold before the final reduce and folds hierarchically if it doesn't fit.

Prompts: prompts/summary_single.txt, summary_chunk.txt, summary_reduce.txt.

Every LLM call in this module (streaming and non-streaming, map and reduce)
is guarded against a repetition-loop degeneration by ``llm.degeneration``
(``guard_stream`` on streams, ``trim`` on complete text) — see that module's
docstring for the measured incidents and threshold calibration. Streaming
callers of ``stream_summarize`` must ``degeneration.trim`` the accumulated
summary before persisting it (the guard stops generation but can't retract
deltas already yielded).

The timestamp rule is source-dependent, threaded the same way as the
recognition-error note: ``_TRANSCRIPT_SOURCE_NOTE`` carries a mechanical
"every bullet MUST start with a copied-verbatim timestamp" rule,
``_DOCUMENT_SOURCE_NOTE`` carries the opposite — an unconditional
prohibition, since a document has no timeline at all and a small local model
measurably fabricates timestamps when the only guard is a parenthetical
exception on an otherwise-mandatory rule. Both live inside ``{source_note}``
in all three prompts (single/chunk/reduce) rather than as a rule duplicated
three times with its own escape hatch — one selection point
(``_source_note``), same as everywhere else this note is used.

This module has no notion of "visual findings" as a separate input anymore.
Summary-time frame-analysis findings (``workers.pipeline``'s
``_run_frame_analysis`` / ``llm/vision.py``) are woven directly into the
transcript TEXT before it ever reaches this module, via
``workers.timecodes.inject_visual_findings`` — each finding becomes its own
``⟦PICTURE [MM:SS]: ...⟧`` line at its own position in the
material, not a separate labelled block appended after it. See that
function's docstring for why: a prior design appended findings as a
separate list with an explicit "weave, don't enumerate" instruction, and a
real deployed run showed the model ignoring that instruction and emitting
one bullet per finding anyway — the fix changes the SHAPE of the input, not
the wording. Because the findings now travel inside the material itself,
they automatically reach every pass that sees the material — single-pass,
AND the per-chunk map calls that a purely single-pass/reduce placement used
to miss on a long video.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from functools import lru_cache
from pathlib import Path

from src.config import get_config
from src.llm import client as llm_client
from src.llm import degeneration
from src.llm.chunking import pack_lines, split_for_summary
from src.llm.tokens import count_tokens

# Ceiling on the map-phase chunk budget; stream_summarize takes the actual
# budget as min(this, single_pass_token_limit - 1), so a small configured
# threshold shrinks chunks accordingly instead of being ignored.
_CHUNK_TARGET_TOKENS = 4000
_CHUNK_OVERLAP_TOKENS = 200

# Hard cap on reduce-phase folding rounds (see _fold_partials) — pure safety
# net against an infinite loop, never expected to bind in practice: each
# round groups at least a pair of partials together (or bails out early when
# it can't), so a handful of rounds collapses any realistic partial count.
_MAX_REDUCE_FOLD_ITERS = 6

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

# Injected into the summary prompts when the source is a speech-to-text
# transcript (Whisper / auto-captions). Gives the model licence to fix obvious
# recognition errors instead of faithfully echoing garbled terms (e.g. a
# German "GSM-R" heard as "ГСМР … геометрия"). Also carries the timestamp rule
# for this source kind — see the module docstring / .claude/llm.md for why the
# rule itself lives here rather than as separate wording duplicated across the
# three prompt files: it must be exactly as mechanical/unconditional as the
# measured fix requires, and it must never leak into the document case below,
# so it travels with the same from_audio_transcript switch as the rest of the
# note instead of being a parenthetical exception bolted onto one shared rule.
_TRANSCRIPT_SOURCE_NOTE = (
    "The text below is an automatic speech-to-text transcription of audio. It "
    "may contain recognition errors — misheard proper names, foreign words, "
    "and acronyms (an acronym may be spelled phonetically or split apart). Use "
    "context and general knowledge to silently correct obvious such errors in "
    "your summary; do not invent facts the text does not support.\n\n"
    "Timestamp rule: EVERY key point/bullet you write MUST begin with a "
    'timestamp in its own bracket (e.g. "[04:12] ..." or "[0:04:12] ..."), '
    "copied verbatim from whichever timestamp markers already appear in the "
    "material you were given below — never invented, never combined from "
    "several markers into one bracket. A bullet with no leading timestamp is "
    "invalid output."
)

# Injected when the source is a written document (web page / PDF), which has no
# timestamps. Counters the prompt's "include timestamps" rule so a small local
# model doesn't fabricate "[00:42]" markers next to key points (the pipeline
# also strips any that slip through — see workers.timecodes.strip_all_timecodes).
# The prohibition is unconditional, not "omit them if absent" — a small local
# model measurably fabricates [0:00:00]-shaped markers (10 and 35 counted
# across two real page/PDF jobs) when the only guard is a parenthetical
# exception on an otherwise-mandatory rule; see .claude/llm.md.
_DOCUMENT_SOURCE_NOTE = (
    "The text below is a written document (web page or PDF). It has NO "
    "timeline and NO timestamps.\n\n"
    "Timestamp rule: NEVER add a [MM:SS] or [HH:MM:SS] marker, nor a "
    'placeholder standing in for one (e.g. "[Not specified]", "[Не указано]", '
    '"[N/A]", "[—]"), to any bullet — even if the material you were given '
    "below appears to contain one. This document has no timeline to point to."
)


@lru_cache(maxsize=8)
def _load_prompt(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8")


def _safe_title(title: str | None) -> str:
    """Plug into prompts where {title} is expected. Empty when missing —
    no language-specific placeholder text."""
    return title.strip() if title and title.strip() else ""


# Appended only when transcript lines carry speaker labels, so prompts for
# unlabelled material stay byte-identical.
SPEAKER_LABELS_NOTE = (
    "Lines are prefixed with the speaker (\"[MM:SS] Name: ...\"), labelled "
    "automatically. Attribute statements to people when it helps. If a "
    "speaker clearly introduces themself, use their real name instead of "
    "\"Speaker N\"; never invent names."
)


def _source_note(*, from_audio_transcript: bool, speaker_labels: bool = False) -> str:
    note = _TRANSCRIPT_SOURCE_NOTE if from_audio_transcript else _DOCUMENT_SOURCE_NOTE
    return f"{note}\n\n{SPEAKER_LABELS_NOTE}" if speaker_labels else note


def _build_single_pass_prompt(
    text: str,
    *,
    title: str | None,
    output_language: str,
    source_note: str,
) -> str:
    template = _load_prompt("summary_single.txt")
    return template.format(
        output_language=output_language,
        title=_safe_title(title),
        text=text,
        source_note=source_note,
    )


async def _stream_single_pass(
    text: str,
    *,
    title: str | None,
    output_language: str,
    source_note: str,
) -> AsyncIterator[str]:
    prompt = _build_single_pass_prompt(
        text,
        title=title,
        output_language=output_language,
        source_note=source_note,
    )
    # guard_stream stops a small local model that locked into a repetition
    # loop from burning the whole max_tokens budget — see llm/degeneration.py.
    # It can't retract deltas already yielded: callers of stream_summarize
    # run degeneration.trim on the accumulated text before persisting.
    async for delta in degeneration.guard_stream(
        llm_client.stream_complete(prompt, max_tokens=2000, temperature=0.3),
        label="summary single-pass",
    ):
        yield delta


async def _summarize_chunk(
    chunk: str,
    *,
    title: str | None,
    output_language: str,
    source_note: str,
    n: int,
    total: int,
) -> str:
    template = _load_prompt("summary_chunk.txt")
    prompt = template.format(
        output_language=output_language,
        title=_safe_title(title),
        chunk=chunk,
        n=n,
        total=total,
        source_note=source_note,
    )
    result = (await llm_client.complete(prompt, max_tokens=1500, temperature=0.3)).strip()
    # Non-streaming call — nothing to abort mid-generation — but a
    # degenerate chunk summary must not be fed into the reduce phase as if
    # it were legitimate content, so trim it the same way the streaming
    # paths would have. See llm/degeneration.py.
    return degeneration.trim(result, label=f"summary chunk {n}/{total}")


def _build_reduce_prompt(
    partials: list[str],
    *,
    title: str | None,
    output_language: str,
    source_note: str,
) -> str:
    combined = "\n\n---\n\n".join(partials)
    template = _load_prompt("summary_reduce.txt")
    return template.format(
        output_language=output_language,
        title=_safe_title(title),
        combined=combined,
        source_note=source_note,
    )


async def _stream_reduce(
    partials: list[str],
    *,
    title: str | None,
    output_language: str,
    source_note: str,
) -> AsyncIterator[str]:
    prompt = _build_reduce_prompt(
        partials,
        title=title,
        output_language=output_language,
        source_note=source_note,
    )
    async for delta in degeneration.guard_stream(
        llm_client.stream_complete(prompt, max_tokens=2000, temperature=0.3),
        label="summary reduce",
    ):
        yield delta


async def _intermediate_reduce(
    group: list[str],
    *,
    title: str | None,
    output_language: str,
    source_note: str,
) -> str:
    """One non-streaming reduce pass over a GROUP of partial summaries.

    Only used when the final reduce's input would itself blow the context
    budget (see ``_fold_partials``). Reuses ``summary_reduce.txt`` rather
    than adding a second prompt file: its instructions ("combine these chunk
    summaries into Key takeaways + Key points, preserve markers") describe
    exactly the operation an intermediate fold needs too — the caller just
    treats the output as one more partial instead of the final answer.
    """
    prompt = _build_reduce_prompt(
        group, title=title, output_language=output_language, source_note=source_note
    )
    result = (await llm_client.complete(prompt, max_tokens=1500, temperature=0.3)).strip()
    # Same reasoning as _summarize_chunk: a degenerate intermediate fold
    # would otherwise poison the next fold round / the final reduce.
    return degeneration.trim(result, label="summary intermediate reduce")


async def _fold_partials(
    partials: list[str],
    *,
    title: str | None,
    output_language: str,
    source_note: str,
    budget: int,
) -> list[str]:
    """Collapse `partials` until their joined size fits `budget`: even with
    every map-phase chunk correctly bounded, enough of them can still
    produce partials whose concatenation alone exceeds the reduce budget.

    Groups with ``pack_lines`` (a partial is atomic — never split mid-
    sentence, only combined with neighbours) and reduces each multi-item
    group via ``_intermediate_reduce``. Bounded by ``_MAX_REDUCE_FOLD_ITERS``
    and bails out early if a round can't shrink the count — both are just
    infinite-loop guards; the caller streams whatever comes back regardless.
    """
    current = partials
    for _ in range(_MAX_REDUCE_FOLD_ITERS):
        if len(current) <= 1:
            return current
        combined_tokens = count_tokens("\n\n---\n\n".join(current))
        if combined_tokens <= budget:
            return current
        groups = pack_lines(current, target_tokens=budget)
        if len(groups) >= len(current):
            # Packing couldn't shrink the count (every partial is already
            # its own oversized group) — further rounds can't help either.
            return current
        folded: list[str] = []
        for group in groups:
            if len(group) == 1:
                folded.append(group[0])
            else:
                folded.append(
                    await _intermediate_reduce(
                        group,
                        title=title,
                        output_language=output_language,
                        source_note=source_note,
                    )
                )
        current = folded
    return current


async def stream_summarize(
    text: str,
    *,
    title: str | None,
    output_language: str,
    from_audio_transcript: bool = False,
    speaker_labels: bool = False,
) -> AsyncIterator[str]:
    """Stream a summary of ``text`` token by token.

    For inputs below ``config.llm.single_pass_token_limit`` we ask the LLM
    once with streaming. For longer inputs we fall back to map-reduce: the
    map phase runs silently (chunks are summarised one at a time — streaming
    each would interleave nonsense, and ``llm.client._llm_lock()`` serialises
    every call anyway), then the reduce phase streams its output to the caller.

    ``from_audio_transcript`` adds a note telling the model the source is a
    speech-to-text transcript that may contain recognition errors to correct.

    This function has no notion of "visual findings" — any summary-time
    on-screen findings are expected to already be woven into ``text`` by the
    caller (``workers.timecodes.inject_visual_findings``) before it ever
    reaches here. See the module docstring for why: they now travel as
    ordinary ``[MM:SS] ⟦PICTURE: ...⟧`` lines inside the material,
    so whatever this function does with ``text`` — single-pass, or split
    into map-phase chunks — carries them along automatically, including into
    per-chunk map calls, which the previous separate-block design never
    reached on a long video.
    """
    if not text or not text.strip():
        return

    note = _source_note(
        from_audio_transcript=from_audio_transcript, speaker_labels=speaker_labels
    )
    threshold = get_config().llm.single_pass_token_limit
    if count_tokens(text) < threshold:
        async for delta in _stream_single_pass(
            text,
            title=title,
            output_language=output_language,
            source_note=note,
        ):
            yield delta
        return

    # Map-reduce path. Run map phase to completion, then stream the reduce.
    # Derive the chunk budget from `threshold` itself (capped at the usual
    # 4000) so a smaller-than-usual single_pass_token_limit can't hand back
    # a chunk too big to ever single-pass — with a normal config this is
    # just 4000, unchanged.
    chunk_target = min(_CHUNK_TARGET_TOKENS, max(1, threshold - 1))
    chunks = split_for_summary(text, target_tokens=chunk_target, overlap_tokens=_CHUNK_OVERLAP_TOKENS)
    if not chunks:
        return
    # Do NOT read "one chunk" as "safe to single-pass" — check the real size.
    # Should be unreachable now that chunk_target already respects threshold,
    # except for an unsplittable single "word" (chunking.py's own last-resort
    # case); if so, fall through to the ordinary map phase below instead of
    # single-passing an oversized chunk.
    if len(chunks) == 1 and count_tokens(chunks[0]) < threshold:
        async for delta in _stream_single_pass(
            chunks[0], title=title, output_language=output_language, source_note=note
        ):
            yield delta
        return

    total = len(chunks)
    # Sequential map phase — llm.client._LLM_LOCK serialises every call anyway,
    # so spawning N tasks just queues them on the lock without any speedup.
    partials: list[str] = []
    for i, c in enumerate(chunks):
        partials.append(
            await _summarize_chunk(
                c,
                title=title,
                output_language=output_language,
                source_note=note,
                n=i + 1,
                total=total,
            )
        )
    # Reduce phase's own budget guard — see _fold_partials docstring for why
    # this is a separate failure mode from the map-phase chunk-size fix
    # above (correctly-bounded chunks can still produce enough partials that
    # THEIR join alone exceeds the model's context).
    partials = await _fold_partials(
        list(partials),
        title=title,
        output_language=output_language,
        source_note=note,
        budget=threshold,
    )
    async for delta in _stream_reduce(
        partials,
        title=title,
        output_language=output_language,
        source_note=note,
    ):
        yield delta


__all__ = ["stream_summarize"]
