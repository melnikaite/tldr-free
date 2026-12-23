"""Side-panel view state: where the reader left each item.

``GET/PATCH /jobs/{job_id}/view-state`` — per job: active tab, a scroll
anchor per tab, last playback position (also returned inline as
``JobDetails.view_state`` so opening a job costs no extra round trip).

``GET/PUT /view-state/page`` — per page URL: the job last shown for it
(page job or one of its video chips' jobs).

Writes never bump ``Job.updated_at`` and publish no events (see the repo
helpers). Plain ``def`` handlers: synchronous SQL runs in the threadpool.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status

from src.api.schemas import JobViewState, JobViewStateUpdate, PageViewState
from src.storage import repo

router = APIRouter(tags=["view-state"])


@router.get("/jobs/{job_id}/view-state", response_model=JobViewState)
def get_view_state(job_id: str) -> JobViewState:
    if repo.get_job(job_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"job {job_id} not found")
    raw = repo.get_view_state(job_id)
    return JobViewState.model_validate(raw) if raw else JobViewState()


@router.patch("/jobs/{job_id}/view-state", response_model=JobViewState)
def patch_view_state(job_id: str, body: JobViewStateUpdate) -> JobViewState:
    # Only fields the client actually sent: an omitted field keeps its
    # stored value, an explicit null clears it.
    changes = body.model_dump(include=body.model_fields_set)
    raw = repo.update_view_state(job_id, changes)
    if raw is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"job {job_id} not found")
    return JobViewState.model_validate(raw)


@router.get("/view-state/page", response_model=PageViewState)
def get_page_view_state(url: str = Query(min_length=1, max_length=4096)) -> PageViewState:
    return PageViewState(url=url, job_id=repo.get_page_view_state(url))


@router.put("/view-state/page", response_model=PageViewState)
def put_page_view_state(body: PageViewState) -> PageViewState:
    if not repo.set_page_view_state(body.url, body.job_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"job {body.job_id} not found")
    return body
