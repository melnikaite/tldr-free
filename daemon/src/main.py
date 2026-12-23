"""FastAPI entry point. Run via:

    uvicorn src.main:app --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api import ai, diagnostics, events, health, jobs, view_state, workers
from src.api import config as config_api
from src.config import DAEMON_VERSION, get_config
from src.logging_setup import configure_logging
from src.storage import repo
from src.storage.db import dispose_engine, init_engine
from src.storage.migrations import run_migrations
from src.workers import qa_turns
from src.workers.queue import get_queue, re_enqueue_pending
from src.workers.retention import retention_worker
from src.workers.runner import whisper_worker

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    config = get_config()
    configure_logging(config)
    log.info("TLDR daemon v%s starting", DAEMON_VERSION)

    engine = init_engine()
    applied = run_migrations(engine)
    if applied:
        log.info("storage: applied migrations: %s", applied)
    else:
        log.info("storage: schema up to date")

    # Whisper queue + worker.
    queue = get_queue()
    try:
        re_enqueued = await re_enqueue_pending(queue, repo)
        if re_enqueued:
            log.info("workers: re-enqueued %d pending youtube job(s)", re_enqueued)
    except Exception:
        log.exception("workers: re-enqueue on startup failed")

    # Transcript translations left in ``running`` from before the restart.
    # We have raw_text in the DB and the language code on the row, so we
    # just spawn the worker again — it restarts the translation from
    # chunk 0 (no partial-chunk checkpointing). User sees the spinner
    # continue without having to click Retry.
    try:
        from src.workers import translator
        n = translator.re_enqueue_running_on_startup()
        if n:
            log.info("workers: re-enqueued %d in-flight translation(s)", n)
    except Exception:
        log.exception("workers: translation re-enqueue on startup failed")

    # A small pool, not a single coroutine — whisper.max_concurrent_jobs
    # worker instances all pull from the same queue concurrently. This is
    # what lets a short job's chunks interleave with a long job's instead of
    # queueing behind all of it (head-of-line blocking). Each instance is
    # otherwise identical to the old single worker; the Whisper HTTP calls
    # they make are separately throttled (global + per-job semaphores in
    # transcribe.py) so raising the pool size doesn't imply more concurrent
    # backend load — see WhisperConfig.max_concurrent_requests.
    n_whisper_workers = max(1, get_config().whisper.max_concurrent_jobs)
    worker_tasks: list[asyncio.Task[None]] = [
        asyncio.create_task(whisper_worker(queue, repo), name=f"whisper-worker-{i}")
        for i in range(n_whisper_workers)
    ]

    # Periodic retention sweep (deletes jobs older than config.storage.retention_days).
    retention_task: asyncio.Task[None] = asyncio.create_task(
        retention_worker(),
        name="retention-worker",
    )

    try:
        yield
    finally:
        log.info("TLDR daemon shutting down")
        await qa_turns.cancel_all()
        for t in worker_tasks:
            t.cancel()
        retention_task.cancel()
        await asyncio.gather(*worker_tasks, retention_task, return_exceptions=True)
        dispose_engine()


app = FastAPI(
    title="TLDR",
    version=DAEMON_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["chrome-extension://*"],
    allow_origin_regex=r"chrome-extension://.*",
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(jobs.router)
app.include_router(ai.router)
app.include_router(events.router)
app.include_router(workers.router)
app.include_router(health.router)
app.include_router(config_api.router)
app.include_router(diagnostics.router)
app.include_router(view_state.router)
