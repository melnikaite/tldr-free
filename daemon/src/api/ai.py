"""POST /ai/qa — streaming Q&A endpoint, and GET /ai/qa/{job_id}/live.

POST persists the user's question, then starts a detached QA turn (see
``workers/qa_turns.py``) that outlives the HTTP connection: the SSE response
only relays the turn's events. The turn persists the assistant message and
ends with `done` (carrying its message_id) or `error`. One turn per job at a
time (409 otherwise). GET .../live re-attaches to a turn in flight.

Stream framing: text/event-stream, each frame is ``data: <json>\\n\\n``.
The stream ends with either `done` or `error`.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from src.api.schemas import AIStreamRequest, JobStatus
from src.storage import repo
from src.workers import qa_turns
from src.workers.broker import error_event

log = logging.getLogger(__name__)

router = APIRouter(prefix="/ai", tags=["ai"])


async def _single(event: dict[str, Any]) -> AsyncIterator[str]:
    yield qa_turns.sse(event)


@router.post(
    "/qa",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": (
                "SSE stream of AIStageEvent / AIDeltaEvent / AIDoneEvent (or AIErrorEvent). "
                "Triggers a new QA call, streams the answer, persists both messages."
            ),
        }
    },
)
async def qa(req: AIStreamRequest) -> StreamingResponse:
    job = repo.get_job(req.job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"job {req.job_id} not found")
    if job.status != JobStatus.DONE.value:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"job {req.job_id} is not done yet (status={job.status!r}); "
            "wait for the summary before asking questions",
        )
    try:
        turn = qa_turns.reserve(job.id)
    except qa_turns.TurnInFlight:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "a question about this page is already being answered; "
            "wait for that answer before asking another",
        ) from None

    # Persist the user's question first — even if the LLM crashes mid-stream
    # (or the client goes away), the question stays in history.
    question = req.question.strip()
    try:
        repo.add_message(job.id, role="user", content=question)
    except Exception as exc:
        qa_turns.release(turn)
        log.exception("failed to persist user message for job %s", job.id)
        return StreamingResponse(
            _single(error_event(f"could not save message: {exc}")),
            media_type="text/event-stream",
        )

    queue = turn.subscribe()  # before the task runs, so no event is missed
    qa_turns.start_turn(turn, job, question)
    return StreamingResponse(qa_turns.relay(turn, queue), media_type="text/event-stream")


@router.get(
    "/qa/{job_id}/live",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": (
                "Re-attach to the job's in-flight QA turn: a snapshot (stage, frames, "
                "accumulated text as one delta) then live events until done/error."
            ),
        },
        404: {"description": "No QA turn in flight for this job."},
    },
)
async def qa_live(job_id: str) -> StreamingResponse:
    turn = qa_turns.get_turn(job_id)
    if turn is None or turn.finished:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no QA turn in flight for job {job_id}")
    queue = turn.subscribe()
    return StreamingResponse(qa_turns.relay(turn, queue), media_type="text/event-stream")


