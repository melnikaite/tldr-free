"""Diarization speakers: JobDetails derivation + PATCH /jobs/{id}/speakers."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import jobs as jobs_api
from src.storage import repo
from src.storage.db import dispose_engine, init_engine
from src.storage.migrations import run_migrations

SEGMENTS = [
    {"start": 0.4, "end": 2.0, "text": "Hi.", "speaker": 0},
    {"start": 2.0, "end": 4.0, "text": "Welcome.", "speaker": 0},
    {"start": 4.7, "end": 9.0, "text": "Thanks.", "speaker": 1},
    {"start": 9.0, "end": 10.0, "text": "[Music]"},
    {"start": 10.5, "end": 12.0, "text": "So.", "speaker": 0},
]


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    init_engine(tmp_path / "sp.db")
    from src.storage.db import get_engine

    run_migrations(get_engine())
    app = FastAPI()
    app.include_router(jobs_api.router)
    try:
        with TestClient(app) as c:
            yield c
    finally:
        dispose_engine()


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    seen: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(repo, "_publish_job_event", lambda a, p: seen.append((a, p)))
    return seen


def _job(segments: list[dict[str, Any]] = SEGMENTS) -> str:
    job = repo.create_job(url="https://example.com/v", kind="media")
    repo.set_extracted(
        job.id, raw_text="x", transcript_source="whisper",
        raw_segments_json=json.dumps(segments),
    )
    return job.id


def test_derived_speakers_and_turns(client: TestClient) -> None:
    job = repo.get_job(_job())
    speakers = jobs_api._derive_speakers(job)
    assert [(s.id, s.name, s.talk_seconds) for s in speakers] == [
        (0, None, 5.1), (1, None, 4.3),
    ]
    turns = jobs_api._derive_speaker_turns(job.raw_segments_json)
    assert [(t.start_seconds, t.end_seconds, t.speaker) for t in turns] == [
        (0.0, 4.0, 0), (4.0, 9.0, 1), (10.0, 12.0, 0),
    ]


def test_no_speakers_reads_empty() -> None:
    assert jobs_api._derive_speaker_turns(json.dumps([{"start": 0, "text": "a"}])) == []
    assert jobs_api._derive_speaker_turns(None) == []
    assert jobs_api._derive_speaker_turns("garbage") == []


def test_patch_merges_cleans_and_clears(
    client: TestClient, events: list[tuple[str, dict[str, Any]]]
) -> None:
    job_id = _job()
    r = client.patch(f"/jobs/{job_id}/speakers", json={"names": {"0": "  Alice \n Example "}})
    assert r.status_code == 200
    assert r.json()["speakers"][0] == {"id": 0, "name": "Alice Example", "talk_seconds": 5.1}
    assert any(a == "updated" for a, _ in events)

    r = client.patch(f"/jobs/{job_id}/speakers", json={"names": {"1": "x" * 200}})
    body = r.json()["speakers"]
    assert body[0]["name"] == "Alice Example"
    assert body[1]["name"] == "x" * 80

    r = client.patch(f"/jobs/{job_id}/speakers", json={"names": {"0": None, "1": "  "}})
    assert [s["name"] for s in r.json()["speakers"]] == [None, None]
    assert repo.get_job(job_id).speaker_names_json is None


def test_patch_unknown_job_and_speaker(client: TestClient) -> None:
    assert client.patch("/jobs/nope/speakers", json={"names": {"0": "a"}}).status_code == 404
    job_id = _job()
    assert client.patch(f"/jobs/{job_id}/speakers", json={"names": {"5": "a"}}).status_code == 422
    assert client.patch(f"/jobs/{job_id}/speakers", json={"names": {"x": "a"}}).status_code == 422


def test_bundle_speaker_names_validation() -> None:
    from src.storage.bundle import _build_speaker_names_json

    assert _build_speaker_names_json(None) is None  # older bundles
    assert _build_speaker_names_json("bad") is None
    assert json.loads(_build_speaker_names_json('{"0": "Ann", "x": "B", "1": ""}') or "") == {
        "0": "Ann"
    }
