"""In-flight Q&A turns, detached from the HTTP connection that started them.

A QA turn (plan → search → synthesis, see ``llm/qa.py``) can sit 20–40 s in
LLM prefill before the first token. If it ran inside the StreamingResponse
generator, a side panel closing/reloading in that window would cancel the
LLM call and lose the answer. So each turn runs as its own asyncio task:

- ``start_turn`` registers the turn (one per job at a time — a second one
  raises ``TurnInFlight``) and spawns the task. The caller persists the
  user's question BEFORE calling it.
- The task streams the answer, runs the degeneration watch / trim /
  ``clean_answer`` / timecode stripping, persists the assistant message, and
  publishes broker-shaped events (stage / frames / delta / done / error) to
  every subscriber.
- ``relay`` turns a subscription into SSE frames for one HTTP response. It
  starts with a snapshot (stage, frames, accumulated text as ONE delta), so a
  late subscriber (``GET /ai/qa/{job_id}/live``) catches up, and sends a
  ``: ping`` comment during silent phases so the client's chunk timeout
  doesn't fire. A client disconnect ends only the relay.

The registry is in-memory: a daemon restart cancels in-flight turns (the
question stays in history, no answer) — logged by ``cancel_all``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from src.api.schemas import AUDIO_TRANSCRIPT_SOURCES
from src.config import get_config
from src.llm import degeneration
from src.llm import qa as llm_qa
from src.storage import repo
from src.workers import timecodes
from src.workers.broker import delta_event, done_event, error_event, stage_event

log = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 15.0
HEARTBEAT_FRAME = ": ping\n\n"


class TurnInFlight(Exception):
    """A QA turn for this job is already running."""


@dataclass
class QATurn:
    job_id: str
    stage: str | None = None
    parts: list[str] = field(default_factory=list)
    frame_refs: list[dict[str, Any]] = field(default_factory=list)
    subscribers: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)
    finished: bool = False
    task: asyncio.Task[None] | None = None

    def publish(self, event: dict[str, Any]) -> None:
        if event.get("type") == "stage":
            self.stage = event.get("stage")
        for q in self.subscribers:
            q.put_nowait(event)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        """New subscriber queue, pre-filled with a snapshot of the turn so far."""
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        if self.stage:
            q.put_nowait(stage_event(self.stage))
        if self.frame_refs:
            q.put_nowait({"type": "frames", "items": list(self.frame_refs)})
        if self.parts:
            q.put_nowait(delta_event("".join(self.parts)))
        self.subscribers.add(q)
        return q


_turns: dict[str, QATurn] = {}


def get_turn(job_id: str) -> QATurn | None:
    return _turns.get(job_id)


def is_in_flight(job_id: str) -> bool:
    return job_id in _turns


def reserve(job_id: str) -> QATurn:
    """Claim the job's single QA slot (synchronous — no await between check and set)."""
    if job_id in _turns:
        raise TurnInFlight(job_id)
    turn = QATurn(job_id=job_id)
    _turns[job_id] = turn
    return turn


def release(turn: QATurn) -> None:
    if _turns.get(turn.job_id) is turn:
        del _turns[turn.job_id]


def start_turn(turn: QATurn, job: Any, question: str) -> None:
    """Spawn the detached task for a reserved turn. Subscribe before calling
    if you need every event (the task only starts running at the next await)."""
    turn.task = asyncio.create_task(_run_turn(turn, job, question), name=f"qa-turn-{turn.job_id}")


async def _run_turn(turn: QATurn, job: Any, question: str) -> None:
    job_id = turn.job_id
    try:
        await _produce(turn, job, question)
    except asyncio.CancelledError:
        log.warning(
            "QA turn for job %s cancelled (daemon shutdown?) — question kept, no answer saved",
            job_id,
        )
        turn.publish(error_event("qa cancelled (daemon shutting down)"))
        raise
    except Exception as exc:
        log.exception("QA turn failed for job %s", job_id)
        turn.publish(error_event(f"qa failed: {exc}"))
    finally:
        turn.finished = True
        release(turn)


async def _produce(turn: QATurn, job: Any, question: str) -> None:
    """Stream the answer, post-process it, persist it. Publishes every event."""
    job_id = turn.job_id
    cfg = get_config()

    # Need raw_text or summary_md to ground the answer.
    if not (job.raw_text or job.summary_md):
        turn.publish(error_event("this job has no extracted content yet"))
        return

    turn.publish(stage_event("thinking"))

    from_audio = job.transcript_source in AUDIO_TRANSCRIPT_SOURCES

    # Stop as soon as the answer degenerates into a repetition loop (filler
    # runs, a paragraph/bullet cycle) — see llm/degeneration.py. The streamed
    # deltas can't be retracted, but the `done` event below carries the
    # trimmed answer and the side panel re-renders the bubble from it.
    label = f"qa job {job_id}"
    watch = degeneration.LoopWatch(label)
    answer_stream = llm_qa.stream_answer(
        job=job,
        question=question,
        output_language=cfg.output.language_name,
        from_audio=from_audio,
    )
    async for item in answer_stream:
        if isinstance(item, str):
            turn.parts.append(item)
            turn.publish(delta_event(item))
            if watch.feed(item):
                # Closing the generator cancels the LLM request.
                await degeneration.aclose_quietly(answer_stream)
                break
        elif item.get("type") == "frames":
            # From the LOOK step — persisted with the assistant message so a
            # reopened chat renders the same thumbnails without redoing it.
            turn.frame_refs.extend(item.get("items") or [])
            turn.publish(item)
        else:
            # Stage event from tool use (e.g. {"type": "stage", "stage": "searching"}).
            turn.publish(item)

    # Cut the looped tail (if any), then strip leftover filler lines (bare
    # [MM:SS] dumps, tag-only lines) that a loop cut doesn't cover because
    # they sit mid-answer, so the stored — and reloaded — message is clean.
    answer = llm_qa.clean_answer(degeneration.trim("".join(turn.parts), label=label).strip())
    # Document sources (web page / PDF) have no timecodes to begin with, so
    # any [MM:SS] marker here is a model hallucination — strip it deterministically.
    if not from_audio:
        answer = timecodes.strip_all_timecodes(answer)
    if not answer:
        log.warning("QA turn for job %s produced an empty answer — nothing persisted", job_id)
        turn.publish(error_event("LLM returned empty answer"))
        return

    try:
        assistant = repo.add_message(
            job_id, role="assistant", content=answer, frame_refs=turn.frame_refs or None
        )
    except Exception:
        log.exception("failed to persist assistant message for job %s", job_id)
        turn.publish(done_event(answer, message_id=None))
        return
    log.info(
        "QA answer persisted for job %s (message %s, %d chars)", job_id, assistant.id, len(answer)
    )
    turn.publish(done_event(answer, message_id=assistant.id))


def sse(event: dict[str, Any]) -> str:
    """Encode one broker-shaped event as a single SSE frame."""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def relay(
    turn: QATurn,
    queue: asyncio.Queue[dict[str, Any]],
    *,
    heartbeat: float = HEARTBEAT_SECONDS,
) -> AsyncIterator[str]:
    """SSE frames for one subscriber until done/error. Disconnect ends only this."""
    terminal = False
    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=heartbeat)
            except TimeoutError:
                yield HEARTBEAT_FRAME
                continue
            yield sse(event)
            if event.get("type") in ("done", "error"):
                terminal = True
                return
    finally:
        turn.subscribers.discard(queue)
        if not terminal and not turn.finished:
            log.info(
                "QA client for job %s disconnected; the turn continues in the background",
                turn.job_id,
            )


async def cancel_all() -> None:
    """Cancel every in-flight turn (daemon shutdown). Each logs its own cancel."""
    tasks = [t.task for t in list(_turns.values()) if t.task is not None and not t.task.done()]
    for t in tasks:
        t.cancel()
    if tasks:
        log.warning("cancelling %d in-flight QA turn(s) on shutdown", len(tasks))
        with contextlib.suppress(Exception):
            await asyncio.gather(*tasks, return_exceptions=True)


def reset() -> None:
    """Test helper: forget all turns (does not cancel tasks)."""
    _turns.clear()
