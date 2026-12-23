# Events and SSE

## Three SSE surfaces, one broker

The daemon produces SSE streams from three places, all wired through the
same in-memory pub/sub (`workers.broker`):

- **POST /ai/stream** — body shape decides:
  - `{job_id}` → SUMMARY mode: subscribes the per-job channel.
  - `{job_id, question}` → QA mode: triggers a fresh QA call, persists
    user + assistant messages, streams the answer.
- **POST /ai/qa** / **GET /ai/qa/{job_id}/live** — QA turns. See
  "QA turns outlive the HTTP connection" below.
- **GET /events** — single global stream for Library + Side panel.
  Subscribes the global broker. Clients narrow the firehose with
  `?types=job,workers,done,error` (server-side filter, so the high-volume
  per-token `delta` chatter never reaches surfaces that only need status).

The per-job broker (`JobEventBroker`) mirrors every event into the global
broker (`EventBroker`) with `job_id` attached. So `/events` sees stage /
delta / done / error AND job/workers state changes on **one connection per
UI surface**. This matters because Chrome's 6-per-origin HTTP/1.1 cap will
stall fetches once you open per-job SSEs in parallel.

## Event shapes (uniform regardless of mode)

- AI streams — `AIStageEvent | AIDeltaEvent | AIDoneEvent | AIErrorEvent | AIFramesEvent`
- Job-list — `job_event(action, job)` where `action ∈ {created, updated, deleted}`
- Workers state — `workers_event({paused, queue_size, running})`

`AIStageEvent.percent` (optional, key present only when set) is an
ESTIMATED percent of the stage — today only `transcribing`
(`workers/transcribe_progress.py`): a ticker in `runner.py` republishes
the stage at most ~1/s, only when the integer changes, never 100 while
running, and is always stopped before the next stage is published. The
broker keeps the latest value in memory (`_stage_percents`, dropped on any
other stage / done / error) and `JobSummary`/`JobDetails`/`job_event`
expose it as `progress_percent`. No `job` event per tick: the Library
subscribes to `stage` and patches one badge in place.

`AIFramesEvent` (`{"type": "frames", "items": [FrameRef, ...]}`) is QA-only
and rides the same `/ai/stream` connection as the token deltas, not a
separate stream. It's emitted at most once per QA turn — after the LOOK
step (see llm.md) finishes inspecting whichever video moments the model
chose — and only when at least one moment's frames were rated relevant;
a turn with no video, no candidates, or nothing relevant never emits it.
`workers/qa_turns.py` also collects the same items into `Message.frame_refs_json` on
the assistant row it persists, so `GET /jobs/{id}/messages` replays the
identical thumbnails on reload without re-running LOOK.

## QA turns outlive the HTTP connection

Synthesis can sit 20–40 s in LLM prefill before the first token; a side
panel closing/reloading in that window used to cancel the generator and
lose the answer. So POST /ai/qa persists the user message, reserves the
job's single QA slot (`workers/qa_turns.py`; a second POST for the same job
while one is in flight → **409**), and spawns a detached asyncio task that
streams, post-processes (degeneration watch/trim, `clean_answer`, timecode
stripping) and persists the assistant message. The SSE response only
*relays* the task's events; a client disconnect ends the relay (logged at
INFO), never the turn.

- `GET /jobs/{id}/messages` carries `qa_in_flight: bool`.
- `GET /ai/qa/{job_id}/live` re-attaches: a snapshot (current stage, frames,
  accumulated text as ONE delta) then live events until done/error; 404
  when nothing is in flight.
- Relays send a `: ping` SSE comment every ~15 s of silence so the client's
  per-chunk stall timeout (`SSE_CHUNK_TIMEOUT_MS`) never fires during
  prefill. The client parser ignores comment lines.
- The registry is in memory: daemon shutdown cancels in-flight turns
  (logged; the question stays in history with no answer).

## When adding new capabilities

Prefer extending the request body of `/ai/stream` over creating a new
endpoint. For new app-wide state, publish via the global broker; don't
invent a sibling SSE endpoint.

## State-changing repo functions auto-publish

Every function in `src/storage/repo.py` that mutates a Job row publishes
the matching `job_event` itself as a side effect: `create_job` → created,
`update_status` / `mark_done` / `mark_failed` / `set_extracted` /
`reset_for_retry` → updated, `delete_job` / `delete_jobs_older_than` →
deleted. `set_audio` is intentionally silent (internal plumbing the UI
doesn't render).

The invariant: "DB write happened" and "UI told" are inseparable. Callers
in `api/jobs.py`, `workers/pipeline.py`, `workers/runner.py` no longer
need (and don't have) explicit emit calls. Three real bugs we hit
(title-not-updating, dedup race, pause-broken) all came from a state
change that forgot its event publish — the auto-emit closes the gap.

New write functions follow the same pattern: late import the broker inside
a `_publish_*` helper, wrap publish in `contextlib.suppress(Exception)` so
broker hiccups never roll back the user's write.

Likewise `workers.control.WorkerControl.pause/resume` publishes
`workers_event` itself — `api/workers.py` is just a thin endpoint.
