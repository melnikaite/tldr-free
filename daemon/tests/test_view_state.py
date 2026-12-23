"""Side-panel view state (migration v14): storage + API."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import view_state as view_state_api
from src.storage import repo
from src.storage.db import dispose_engine, init_engine
from src.storage.migrations import run_migrations


@pytest.fixture
def isolated_db(tmp_path: Path) -> Iterator[Any]:
    engine = init_engine(tmp_path / "vs.db")
    run_migrations(engine)
    try:
        yield engine
    finally:
        dispose_engine()


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    seen: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(repo, "_publish_job_event", lambda a, p: seen.append((a, p)))
    return seen


@pytest.fixture
def client(isolated_db: Any) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(view_state_api.router)
    with TestClient(app) as c:
        yield c


ANCHOR = {"key": "125", "offset": 12.5, "ratio": 0.4}


def test_migration_creates_view_state_tables(isolated_db: Any) -> None:
    raw = isolated_db.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {r[0] for r in cur.fetchall()}
    finally:
        raw.close()
    assert {"job_view_state", "page_view_state"} <= tables


def test_partial_update_keeps_unsent_fields(isolated_db: Any) -> None:
    job = repo.create_job(url="https://example.com/a", kind="media")
    repo.update_view_state(
        job.id,
        {"active_tab": "transcript", "transcript_scroll": ANCHOR, "playback_seconds": 300.0},
    )
    out = repo.update_view_state(job.id, {"summary_scroll": {"key": "3", "offset": 0, "ratio": 0}})
    assert out is not None
    assert out["active_tab"] == "transcript"
    assert out["transcript_scroll"] == ANCHOR
    assert out["playback_seconds"] == 300.0
    # Explicit None clears just that field.
    out = repo.update_view_state(job.id, {"playback_seconds": None})
    assert out is not None
    assert out["playback_seconds"] is None
    assert out["transcript_scroll"] == ANCHOR


def test_update_view_state_unknown_job_and_field(isolated_db: Any) -> None:
    assert repo.update_view_state("nope", {"active_tab": "summary"}) is None
    job = repo.create_job(url="https://example.com/a", kind="media")
    with pytest.raises(ValueError):
        repo.update_view_state(job.id, {"bogus": 1})


def test_saving_view_state_does_not_bump_updated_at_or_publish(isolated_db: Any, events: list) -> None:
    job = repo.create_job(url="https://example.com/a", kind="media")
    before = repo.get_job(job.id)
    assert before is not None
    events.clear()
    repo.update_view_state(job.id, {"active_tab": "summary", "playback_seconds": 42.0})
    repo.set_page_view_state("https://example.com/a", job.id)
    after = repo.get_job(job.id)
    assert after is not None
    assert after.updated_at == before.updated_at
    assert events == []


def test_delete_job_removes_view_state_and_page_refs(isolated_db: Any, events: list) -> None:
    page = repo.create_job(url="https://example.com/p", kind="page")
    video = repo.create_job(url="https://example.com/p#tldr-video=3600", kind="media")
    repo.update_view_state(video.id, {"playback_seconds": 900.0})
    assert repo.set_page_view_state("https://example.com/p", video.id)
    assert repo.set_page_view_state("https://example.com/other", page.id)
    assert repo.delete_job(video.id)
    assert repo.get_view_state(video.id) is None
    assert repo.get_page_view_state("https://example.com/p") is None
    # Another page's memory pointing at a surviving job is untouched.
    assert repo.get_page_view_state("https://example.com/other") == page.id


def test_retention_delete_removes_view_state(isolated_db: Any, events: list) -> None:
    from datetime import UTC, datetime, timedelta

    job = repo.create_job(url="https://example.com/p", kind="page")
    repo.update_view_state(job.id, {"active_tab": "summary"})
    repo.set_page_view_state("https://example.com/p", job.id)
    assert repo.delete_jobs_older_than(datetime.now(UTC) + timedelta(days=1)) == 1
    assert repo.get_view_state(job.id) is None
    assert repo.get_page_view_state("https://example.com/p") is None


def test_page_view_state_set_clear_and_unknown_job(isolated_db: Any) -> None:
    job = repo.create_job(url="https://example.com/p", kind="page")
    assert repo.set_page_view_state("https://example.com/p", job.id)
    assert repo.get_page_view_state("https://example.com/p") == job.id
    assert repo.set_page_view_state("https://example.com/p", None)
    assert repo.get_page_view_state("https://example.com/p") is None
    assert not repo.set_page_view_state("https://example.com/p", "missing")


def test_api_patch_is_partial(client: TestClient) -> None:
    job = repo.create_job(url="https://example.com/a", kind="media")
    r = client.patch(
        f"/jobs/{job.id}/view-state",
        json={"active_tab": "transcript", "transcript_scroll": ANCHOR, "playback_seconds": 61.5},
    )
    assert r.status_code == 200, r.text
    r = client.patch(f"/jobs/{job.id}/view-state", json={"active_tab": "summary"})
    body = r.json()
    assert body["active_tab"] == "summary"
    assert body["transcript_scroll"] == ANCHOR
    assert body["playback_seconds"] == 61.5
    r = client.patch(f"/jobs/{job.id}/view-state", json={"playback_seconds": None})
    assert r.json()["playback_seconds"] is None
    assert client.get(f"/jobs/{job.id}/view-state").json()["active_tab"] == "summary"


def test_api_validation_and_404(client: TestClient) -> None:
    job = repo.create_job(url="https://example.com/a", kind="media")
    assert client.patch(f"/jobs/{job.id}/view-state", json={"active_tab": "chat"}).status_code == 422
    assert client.patch(f"/jobs/{job.id}/view-state", json={"playback_seconds": -1}).status_code == 422
    assert client.patch("/jobs/nope/view-state", json={"active_tab": "summary"}).status_code == 404
    assert client.get("/jobs/nope/view-state").status_code == 404


def test_api_page_state_round_trip(client: TestClient) -> None:
    job = repo.create_job(url="https://example.com/p#tldr-video=100", kind="media")
    url = "https://example.com/p"
    assert client.get("/view-state/page", params={"url": url}).json()["job_id"] is None
    assert client.put("/view-state/page", json={"url": url, "job_id": job.id}).status_code == 200
    assert client.get("/view-state/page", params={"url": url}).json()["job_id"] == job.id
    assert client.put("/view-state/page", json={"url": url, "job_id": "missing"}).status_code == 404
    assert client.put("/view-state/page", json={"url": url, "job_id": None}).status_code == 200
    assert client.get("/view-state/page", params={"url": url}).json()["job_id"] is None


def test_job_details_include_view_state(isolated_db: Any) -> None:
    from src.api import jobs as jobs_api

    job = repo.create_job(url="https://example.com/a", kind="media")
    assert jobs_api.get_job(job.id).view_state is None
    repo.update_view_state(job.id, {"active_tab": "transcript", "playback_seconds": 10.0})
    vs = jobs_api.get_job(job.id).view_state
    assert vs is not None
    assert vs.active_tab == "transcript"
    assert vs.playback_seconds == 10.0
