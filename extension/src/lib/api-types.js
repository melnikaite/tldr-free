// API contract — JSDoc mirror of daemon/src/api/schemas.py.
// Kept in sync MANUALLY. Whenever schemas.py changes, update this file too.
//
// Other files reference these types via JSDoc:
//   /** @import { JobDetails, AIStreamEvent } from "./api-types.js" */
// then annotate variables/parameters with @type / @param.

// ---------------------------------------------------------------------------
// Enums (string literal unions in JSDoc-land)
// ---------------------------------------------------------------------------

/** @typedef {"page" | "youtube" | "media" | "pdf"} JobKind */

/** @typedef {"queued" | "running" | "done" | "failed"} JobStatus */

/** @typedef {"youtube_api" | "youtube_auto_captions" | "site_captions" | "whisper" | "page_extract" | "trafilatura" | "pdf_text" | "pdf_vision"} TranscriptSource */

// ---------------------------------------------------------------------------
// Cookie (forwarded from chrome.cookies.getAll)
// ---------------------------------------------------------------------------

/**
 * @typedef {object} Cookie
 * @property {string} name
 * @property {string} value
 * @property {string} domain
 * @property {string} path
 * @property {boolean} secure
 * @property {boolean} http_only
 * @property {number | null} expires
 */

/**
 * One playable media source discovered by extract.js. The top-scored one
 * drives ``media_url`` of the job; the rest ride along as
 * ``alt_media_candidates`` so the sidepanel can render a "wrong source?"
 * picker without re-running the page scanner.
 *
 * @typedef {object} MediaCandidate
 * @property {string} media_url
 * @property {"video" | "audio" | "iframe"} kind
 * @property {string} label   - Human-readable: <title> attr / aria-label / filename / "Video 2"
 */

/**
 * One request recorded by the extension's network sniffer
 * (lib/stream-sniff.js). Times are ms epoch.
 *
 * @typedef {object} SniffedStream
 * @property {string} url
 * @property {"hls" | "dash" | "subtitle"} kind
 * @property {number} first_seen
 * @property {number} last_seen
 */

/**
 * What the daemon chose out of the sniffed streams (JobDetails.media_selection).
 *
 * @typedef {object} MediaSelection
 * @property {string | null} [audio_name]
 * @property {string | null} [audio_language]
 * @property {string | null} [subtitle_name]
 * @property {string | null} [subtitle_language]
 * @property {boolean} [subtitles_used]   - subtitle track became the transcript (no ASR)
 */

// ---------------------------------------------------------------------------
// POST /jobs (always async — 202 Accepted; client subscribes via /ai/stream)
// ---------------------------------------------------------------------------

/**
 * @typedef {object} JobCreateRequest
 * @property {string} url
 * @property {"page" | "youtube" | "media" | "pdf" | "auto"} kind
 * @property {string | null} [page_text]
 * @property {string | null} [page_title]
 * @property {string | null} [media_url]       - direct media URL (yt-dlp-extractable). Sets kind=media when present under auto.
 * @property {MediaCandidate[] | null} [alt_media_candidates]  - other playable sources on the same page; populates JobDetails.alt_media_candidates for the "wrong source?" picker
 * @property {string | null} [pdf_bytes_b64]   - base64 PDF bytes (file:// only; http(s) PDFs are fetched daemon-side)
 * @property {Cookie[] | null} [cookies]
 * @property {SniffedStream[] | null} [sniffed_streams]  - every manifest/subtitle the tab fetched (network sniffer); daemon picks master, audio rendition and subtitle track from these. Max 100 kept (most recent), http(s) only
 * @property {Record<string, string> | null} [media_headers]  - Referer/Origin/User-Agent the player sent for media_url (network-sniffed streams); daemon allow-lists these three and forwards them to yt-dlp, never persisted
 */

/**
 * @typedef {object} JobCreateResponse
 * @property {string} id
 * @property {JobKind} kind
 * @property {JobStatus} status                          - usually "running" or "queued"
 */

// ---------------------------------------------------------------------------
// GET /jobs
// ---------------------------------------------------------------------------

/**
 * @typedef {object} JobSummary
 * @property {string} id
 * @property {string} url
 * @property {JobKind} kind
 * @property {JobStatus} status
 * @property {string | null} title
 * @property {number | null} duration_seconds
 * @property {string | null} progress_stage
 * @property {number | null} [progress_percent] - in-memory estimate of the
 *   running stage's percent (transcribing only); null when unknown.
 * @property {TranscriptSource | null} transcript_source
 * @property {number | null} [transcript_missing_seconds] - estimated seconds
 *   of source audio Whisper never reliably transcribed after retrying (see
 *   daemon workers/transcribe.py's coverage check). null/absent for
 *   non-Whisper jobs and for complete Whisper transcripts. A positive value
 *   means this "done" job's transcript is known to stop short of the
 *   material's actual length — worth flagging in the UI, not just ignoring.
 * @property {string} created_at  ISO datetime string
 * @property {string} added_at    ISO datetime string - when this job appeared
 *   on THIS machine. Equal to created_at for everything processed locally;
 *   for a job that arrived through a bundle import it's the import moment.
 * @property {string} updated_at
 * @property {string | null} completed_at
 */

/**
 * @typedef {object} TranscriptTranslationSummary
 * @property {string} language_code
 * @property {"queued" | "running" | "done" | "partial" | "failed"} status
 * @property {number} progress_percent
 * @property {string | null} [error]
 */

/**
 * One diarized speaker. ``name`` null = unnamed ("Speaker N", N = id + 1).
 * ``JobDetails.speakers`` is [] or missing (older daemon) when unknown.
 *
 * @typedef {object} Speaker
 * @property {number} id
 * @property {string | null} name
 * @property {number} talk_seconds
 */

/**
 * A stretch spoken by one speaker (original audio timeline, seconds;
 * start floored to match cue markers) — applies to every language.
 *
 * @typedef {object} SpeakerTurn
 * @property {number} start_seconds
 * @property {number} end_seconds
 * @property {number} speaker
 */

/**
 * Body of PATCH /jobs/{id}/speakers. Partial; null or blank clears a
 * name (max 80 chars). Keys are speaker ids as strings.
 *
 * @typedef {object} SpeakerNamesUpdate
 * @property {Record<string, string | null>} names
 */

/**
 * Response of PATCH /jobs/{id}/speakers.
 *
 * @typedef {object} SpeakersResponse
 * @property {Speaker[]} speakers
 */

/**
 * @typedef {object} LowConfidenceRange
 * @property {number} start_seconds - original audio timeline, seconds
 * @property {number} end_seconds   - original audio timeline, seconds
 */

/**
 * A contiguous span where Whisper's coverage recheck couldn't resolve a
 * stretch AND the first pass produced no text at all to fall back on —
 * unlike LowConfidenceRange (unreliable text DOES exist), here the
 * transcript has a genuine hole for this stretch of the timeline. See
 * daemon ``workers.transcribe.TranscribeDiagnostics.record_missing_span`` /
 * ``api.jobs._derive_missing_ranges``.
 *
 * @typedef {object} MissingRange
 * @property {number} start_seconds - original audio timeline, seconds
 * @property {number} end_seconds   - original audio timeline, seconds
 */

/**
 * A contiguous span where VAD positively confirmed there is no speech AND
 * the audio was loud enough to likely be music or some other non-speech
 * sound, rather than a silent pause. Deliberately NOT a kind of
 * MissingRange and never merged with one: a MissingRange means speech was
 * probably lost, this means the opposite — there was likely nothing to
 * lose. A quiet VAD-confirmed-silent span (a genuine pause) produces
 * neither a MissingRange nor a NonSpeechRange. See daemon
 * ``workers.transcribe.TranscribeDiagnostics.record_non_speech_span`` /
 * ``api.jobs._derive_non_speech_ranges``.
 *
 * @typedef {object} NonSpeechRange
 * @property {number} start_seconds - original audio timeline, seconds
 * @property {number} end_seconds   - original audio timeline, seconds
 */

/**
 * Response of GET /jobs/{id}/transcript?lang=…
 *
 * When ``is_pending`` is true, ``text`` is null and the UI should show a
 * placeholder + refetch on the next job_event. ``404`` is reserved for
 * "no such job" and "no such translation row" — in-flight transcripts /
 * translations return 200 with ``is_pending: true``.
 *
 * @typedef {object} TranscriptResponse
 * @property {string | null} text          - full raw_text (or translated text); null when is_pending
 * @property {string | null} language_code - ISO-639-1; null for PDF/HTML jobs
 * @property {boolean} is_original         - true when serving Job.raw_text
 * @property {boolean} [is_pending]        - true when work is still in flight
 */

/**
 * Layout-independent scroll position of one side-panel tab (lib/view-state.js).
 * ``key``: transcript segment start second / summary block index the
 * viewport top sits in; ``offset``: 0..1 of that element's height (px for key ""); ``ratio``:
 * scrollTop / scrollable height, the fallback.
 *
 * @typedef {object} ScrollAnchor
 * @property {string} key       - max 64 chars
 * @property {number} offset
 * @property {number} ratio     - 0..1
 */

/**
 * Where the side panel's reader left a job. GET /jobs/{id}/view-state, and
 * inline as JobDetails.view_state (null = never saved).
 *
 * @typedef {object} JobViewState
 * @property {"summary" | "transcript" | null} [active_tab]
 * @property {ScrollAnchor | null} [summary_scroll]
 * @property {ScrollAnchor | null} [transcript_scroll]
 * @property {number | null} [playback_seconds]
 * @property {string | null} [updated_at]
 */

/**
 * Body of PATCH /jobs/{id}/view-state. Partial: omitted fields keep their
 * stored value, explicit null clears. Never bumps the job's updated_at and
 * publishes no events.
 *
 * @typedef {object} JobViewStateUpdate
 * @property {"summary" | "transcript" | null} [active_tab]
 * @property {ScrollAnchor | null} [summary_scroll]
 * @property {ScrollAnchor | null} [transcript_scroll]
 * @property {number | null} [playback_seconds]   - 0..604800
 */

/**
 * GET /view-state/page?url=… response and PUT /view-state/page body: the
 * job last shown for a page (its own job or a video chip's). job_id null =
 * nothing remembered; PUT with null forgets.
 *
 * @typedef {object} PageViewState
 * @property {string} url
 * @property {string | null} job_id
 */

/**
 * @typedef {JobSummary & {
 *   summary_md: string | null,
 *   error: string | null,
 *   video_id: string | null,
 *   partial_summary: string | null,
 *   transcript_language: string | null,
 *   transcript_translations: TranscriptTranslationSummary[],
 *   low_confidence_ranges: LowConfidenceRange[],
 *   missing_ranges: MissingRange[],
 *   non_speech_ranges: NonSpeechRange[],
 *   alt_media_candidates: MediaCandidate[],
 *   media_selection?: MediaSelection | null,
 *   queued_reason?: ("transcript_unavailable"|"transcript_blocked"|"network_error") | null,
 *   whisper_queue_position?: number | null,
 *   moment_findings?: MomentFinding[],
 *   view_state?: JobViewState | null,
 *   speakers?: Speaker[],
 *   speaker_turns?: SpeakerTurn[]
 * }} JobDetails
 *
 * ``low_confidence_ranges`` are contiguous spans (original audio timeline,
 * seconds) merged from Whisper segments the daemon flagged
 * ``low_confidence`` (see daemon ``workers.transcribe._restore_unresolved_
 * windows`` / ``api.jobs._derive_low_confidence_ranges``). Empty for
 * legacy jobs, non-Whisper jobs, and fully-resolved Whisper transcripts.
 * The transcript view marks any rendered cue whose timestamp falls inside
 * one of these ranges — applies unchanged across every language since the
 * ranges are time-based, not text-based.
 *
 * ``missing_ranges`` are the OTHER half of the same coverage-recheck
 * accounting: contiguous spans where the recheck budget ran out AND the
 * first pass had nothing at all for that stretch (see daemon
 * ``workers.transcribe.TranscribeDiagnostics.record_missing_span`` /
 * ``api.jobs._derive_missing_ranges``). Unlike ``low_confidence_ranges``,
 * there's no text here to mark — the transcript view renders a standalone
 * gap marker between the surrounding cues instead. Time-based, same as
 * ``low_confidence_ranges``. Empty for legacy jobs (diagnostics_json
 * predates this field or is absent entirely), non-Whisper jobs, and any
 * Whisper transcript that never left a fully-unresolved-and-empty span.
 *
 * ``non_speech_ranges`` is a DIFFERENT signal from ``missing_ranges``,
 * read from a separate stored list: contiguous spans where VAD positively
 * confirmed no speech AND the audio was loud enough to likely be music or
 * other non-speech sound (see ``NonSpeechRange`` /
 * ``api.jobs._derive_non_speech_ranges``). Never lost speech, so never
 * counted toward ``transcript_missing_seconds`` and never overlapping a
 * ``missing_ranges`` entry. Empty for every job before this feature
 * existed, plus any job whose VAD-confirmed-silent spans were all too
 * quiet to call music (a plain pause gets no marker on either list).
 *
 * ``queued_reason`` mirrors daemon ``Job.queued_reason``. Only meaningful
 * when ``status === "queued"`` — explains why the transcript fast path
 * deferred this job to the Whisper queue. Lets a cold ``GET /jobs/{id}``
 * show the same explanation a live "stage" SSE event would have (see
 * ``error-hints.js``'s ``describeQueuedDetail``).
 *
 * ``whisper_queue_position`` is sourced live from the daemon's Whisper
 * queue FIFO (``workers.queue.get_queue().position(job.id)``) — distinct
 * from ``queued_reason``, which explains WHY a job deferred to Whisper,
 * not where it currently sits in line. ``null``/absent when the job isn't
 * currently waiting there (not a Whisper job, already picked up by a pool
 * worker, or done/failed).
 *
 * ``moment_findings`` is the summary-time visual-frame analysis step's
 * output (daemon ``workers.pipeline._run_frame_analysis``, driven by
 * ``llm.vision.analyze_summary_frames`` before summarization runs) — see
 * ``MomentFinding`` below. Empty for pages/PDFs, jobs with no timestamped
 * transcript, jobs whose moments were all judged not relevant, and every
 * job that predates this feature.
 */

/**
 * @typedef {object} JobListResponse
 * @property {JobSummary[]} items
 * @property {number} total
 */

// ---------------------------------------------------------------------------
// POST /jobs/delete — bulk delete, used by the Library's selection-bar
// Delete action. Unlike single DELETE /jobs/{id}, this applies regardless
// of job status. The daemon emits the usual `job` deleted event per id, so
// an open Library/side-panel tab updates itself through /events; callers
// should still refetch() as a backstop the same way the import flow does.
// ---------------------------------------------------------------------------

/**
 * @typedef {object} JobDeleteRequest
 * @property {string[]} ids   - max 1000 per call
 */

/**
 * @typedef {object} JobDeleteResponse
 * @property {number} deleted
 */

// ---------------------------------------------------------------------------
// GET /jobs/{id}/diagnostics — a persisted, per-job Whisper diagnostic
// record, distinct from GET /diagnostics (DiagnosticsResponse below, a
// daemon-wide health/config report). Answers "what happened during THIS
// job's transcription" — chunking decision, every coverage-recheck window
// with its verdict, backend/model, yt-dlp version — so a bad Whisper result
// can be diagnosed without reading rotating logs by hand. Same privacy
// posture as GET /diagnostics: never contains cookies or transcript text,
// safe to hand to someone else.
// ---------------------------------------------------------------------------

/**
 * @typedef {object} JobDiagnosticsChunking
 * @property {boolean} chunked
 * @property {number | null} [audio_size_bytes]
 * @property {number | null} [max_upload_bytes]
 * @property {number | null} [num_chunks]
 * @property {number | null} [chunk_seconds]
 * @property {string} [reason]
 */

/**
 * @typedef {"recovered_real_speech" | "confirmed_non_speech" | "decode_loop_again" | "recut_unavailable" | "skipped_too_small"} JobDiagnosticsVerdict
 */

/**
 * One coverage-recheck window and its verdict. `unit` is `"whole"` for an
 * unchunked transcription or `"chunk N/M"` for a chunked one.
 * `window_start`/`window_end` are seconds into the original audio's
 * timeline.
 *
 * @typedef {object} JobDiagnosticsCoverageRecheck
 * @property {string} unit
 * @property {number} index
 * @property {number} of
 * @property {number} window_start
 * @property {number} window_end
 * @property {JobDiagnosticsVerdict} verdict
 */

/**
 * `available=false` (every other field null/empty) for a job that was
 * never Whisper-transcribed, or was transcribed before this feature
 * existed — both read as "nothing to show", not an error.
 *
 * @typedef {object} JobDiagnosticsResponse
 * @property {string} job_id
 * @property {boolean} available
 * @property {JobDiagnosticsChunking | null} [chunking]
 * @property {JobDiagnosticsCoverageRecheck[]} [coverage_rechecks]
 * @property {number | null} [max_coverage_rechecks]
 * @property {number | null} [final_missing_seconds]
 * @property {string | null} [whisper_backend_base_url]
 * @property {string | null} [whisper_model]
 * @property {string | null} [yt_dlp_version]
 */

// ---------------------------------------------------------------------------
// POST /jobs/export, POST /jobs/import — moving a library between machines,
// or letting a machine that can't run local models read summaries/
// transcripts imported from elsewhere.
//
// POST /jobs/export takes `{ids: string[]}` and responds with raw
// `application/zip` bytes (a `Content-Disposition: attachment` filename is
// set, but there's no JSON body to type — daemon-client.js hands callers a
// `Blob`). Only `status: "done"` jobs are actually exportable; the daemon
// silently skips the rest and 400s if nothing in the selection qualifies.
//
// POST /jobs/import takes the raw zip bytes as the request body
// (`Content-Type: application/zip` — NOT multipart, NOT JSON) and responds
// with JobImportResponse below.
// ---------------------------------------------------------------------------

/**
 * One job actually written into the daemon by a bundle import. `job_id` is
 * ALWAYS a freshly assigned id (never whatever id the job had in the
 * exporting daemon) — the importing daemon emits the usual `job` created
 * event for it, same as any other new job.
 *
 * @typedef {object} ImportedJob
 * @property {string} job_id
 * @property {string} url
 * @property {string | null} title
 */

/**
 * One bundle entry that was NOT imported as a new job — either it duplicated
 * a job already present (`reason: "duplicate"`) or the import failed for it
 * (`reason` is then a free-form human-readable message, not a fixed enum).
 *
 * @typedef {object} ImportIssue
 * @property {string} url
 * @property {string | null} title
 * @property {string} reason
 */

/**
 * Response of `POST /jobs/import`, HTTP 200. A malformed or oversized bundle
 * is rejected with 400 before this shape is ever produced.
 *
 * Imported jobs arrive with fresh ids and the daemon emits the usual `job`
 * created events, so an open Library tab updates itself through the
 * existing event stream — callers should still `refetch()` explicitly
 * afterwards in case an event was missed.
 *
 * @typedef {object} JobImportResponse
 * @property {ImportedJob[]} imported
 * @property {ImportIssue[]} skipped
 * @property {ImportIssue[]} failed
 */

// ---------------------------------------------------------------------------
// Chat history (per-job Q&A persistence)
// ---------------------------------------------------------------------------

/**
 * One video frame worth showing the user a thumbnail for. TWO producers
 * share this exact shape (one renderer, see lib/frame-thumbnails.js):
 *   - the QA LOOK step (daemon/src/llm/qa.py) — ONLY when the vision model
 *     reported the frames as genuinely relevant to the question. A moment
 *     that was looked at but found irrelevant still contributes its
 *     finding text to the answer, but never produces a FrameRef.
 *   - `POST /jobs/{id}/frames` (see FrameFetchResponse) — the on-demand
 *     "look" affordance next to a summary line; no vision call involved.
 *
 * `frame_url` is a path rooted at the daemon (`GET /jobs/{id}/frames/...`),
 * not an absolute URL — prefix it with `daemon.baseUrl()` before use, same
 * as every other daemon-served resource.
 *
 * @typedef {object} FrameRef
 * @property {number} seconds
 * @property {string} timecode      - "[MM:SS]"-style label, pre-formatted, no brackets
 * @property {string} phrase        - the deixis phrase that triggered this moment
 * @property {string} frame_url
 */

/**
 * One summary-time visual finding — a deixis moment the pre-summarization
 * frame-analysis step judged as adding something the transcript alone
 * doesn't (daemon ``workers.pipeline._run_frame_analysis`` /
 * ``llm.vision.analyze_summary_frames``, persisted on
 * ``Job.moment_findings_json``, migration v11). Shares seconds/timecode/
 * phrase/frame_url with FrameRef on purpose — one thumbnail renderer
 * serves both — plus `category` (same shape as DeixisMoment.category) and
 * `finding`, the vision model's own descriptive text (this doesn't ride
 * alongside a chat answer the way a QA FrameRef does, so the prose itself
 * needs to be here). Only moments judged relevant ever appear here — a
 * moment that added nothing is dropped, not included with an empty finding.
 *
 * @typedef {object} MomentFinding
 * @property {number} seconds
 * @property {string} timecode      - "[MM:SS]"-style label, pre-formatted, no brackets
 * @property {string} phrase        - the deixis phrase that triggered this moment
 * @property {"action" | "object"} category
 * @property {string} finding       - the vision model's description of what's on screen
 * @property {string | null} [frame_url]
 */

/**
 * One moment where a job's transcript speech points at the video's
 * picture — offered by `GET /jobs/{id}/moments` so the sidepanel can show
 * a "look" affordance next to a summary line's `[MM:SS]` marker that lands
 * near one. EXTERNAL candidates are never included (they point outside the
 * video — a link, an article number — so there's nothing to fetch).
 *
 * @typedef {object} DeixisMoment
 * @property {number} seconds
 * @property {string} timecode          - "[MM:SS]"-style label, no brackets
 * @property {string} phrase
 * @property {"action" | "object"} category
 */

/**
 * @typedef {object} MomentsListResponse
 * @property {DeixisMoment[]} items    - empty (never an error) for a job with no deixis moments
 */

/**
 * Body for `POST /jobs/{id}/frames` — echo back the exact `seconds` value
 * from a `DeixisMoment` (see MomentsListResponse). A value that doesn't
 * match one of the job's own moments 404s.
 *
 * @typedef {object} FrameFetchRequest
 * @property {number} seconds
 * @property {Cookie[]} [cookies]   - forwarded for this request only, never persisted; makes sign-in-gated videos work
 */

/**
 * Response for `POST /jobs/{id}/frames`. Same FrameRef shape the QA LOOK
 * step returns — one thumbnail-row renderer for both (see
 * lib/frame-thumbnails.js). A non-2xx response means the fetch failed;
 * the thrown Error's message (via daemon-client.js's `request()`) carries
 * the daemon's `detail` string.
 *
 * @typedef {object} FrameFetchResponse
 * @property {FrameRef[]} items
 */

/**
 * @typedef {object} ChatMessage
 * @property {number} id
 * @property {string} job_id
 * @property {"user" | "assistant"} role
 * @property {string} content
 * @property {string} created_at  ISO datetime string
 * @property {FrameRef[]} frame_refs  - empty unless a LOOK-step frame actually backed this answer
 */

/**
 * @typedef {object} MessagesListResponse
 * @property {ChatMessage[]} items
 * @property {boolean} [qa_in_flight] a QA turn for this job is still running
 *   in the daemon (it outlives the HTTP connection) — re-attach via
 *   GET /ai/qa/{job_id}/live (daemon.aiQaLive).
 */

// ---------------------------------------------------------------------------
// POST /ai/stream — unified streaming endpoint for ALL AI responses
// ---------------------------------------------------------------------------
// Body shape:
//   { job_id, question? }
//
// Without `question` → SUMMARY mode: subscribe to the job's extraction +
// summarization lifecycle (live or replay cached).
//
// With `question` → QA mode: trigger a new QA call, persist the user +
// assistant messages, stream the answer.
//
// Response is text/event-stream. Each frame: `data: <json>\n\n`. Parse
// <json> as one of AIStreamEvent variants below. Stream ends with `done`
// or `error`.

/**
 * @typedef {object} AIStreamRequest
 * @property {string} job_id
 * @property {string} [question]
 */

/**
 * @typedef {object} AIStageEvent
 * @property {"stage"} type
 * @property {string} stage   - free-form: "queued" | "extracting" | "transcribing" | "ready" | "summarizing" | "thinking" | ...
 * @property {string | null} [detail]
 * @property {number | null} [percent] - estimated percent of the stage
 *   (only "transcribing" sets it; never 100 while running). Absent otherwise.
 */

/**
 * @typedef {object} AIDeltaEvent
 * @property {"delta"} type
 * @property {string} delta - token chunk to append to the message bubble
 */

/**
 * @typedef {object} AIDoneEvent
 * @property {"done"} type
 * @property {string} content - full text (useful for caching)
 * @property {number | null} message_id - assistant Message row id (QA mode only)
 */

/**
 * @typedef {object} AIErrorEvent
 * @property {"error"} type
 * @property {string} error
 */

/**
 * Emitted once, after the LOOK step finishes, ONLY when at least one
 * inspected video moment turned out relevant (see FrameRef). Never emitted
 * when the LOOK step didn't run, or ran but found nothing relevant to show.
 *
 * @typedef {object} AIFramesEvent
 * @property {"frames"} type
 * @property {FrameRef[]} items
 */

/** @typedef {AIStageEvent | AIDeltaEvent | AIDoneEvent | AIErrorEvent | AIFramesEvent} AIStreamEvent */

// ---------------------------------------------------------------------------
// GET /health
// ---------------------------------------------------------------------------

/**
 * @typedef {object} HealthResponse
 * @property {"ok" | "degraded"} status
 * @property {number} queue_size
 * @property {number} queue_running
 * @property {boolean} llm_backend_reachable
 * @property {string[]} llm_backend_models
 * @property {string | null} [llm_backend_error]
 * @property {boolean} whisper_configured - true iff whisper.base_url and whisper.model are both set (no network probe)
 * @property {string} version
 */

// ---------------------------------------------------------------------------
// GET/PATCH /config, POST /config/test — daemon settings editable from the
// options page instead of hand-editing tldr.yaml. Secrets are write-only:
// api_key is never echoed back, only api_key_set/api_key_hint/api_key_source.
// ---------------------------------------------------------------------------

/** @typedef {"env" | "keychain" | "file" | "inline" | "none"} ApiKeySource */

/** @typedef {"file" | "keychain" | "inline"} ApiKeyStorage */

/**
 * @typedef {object} LLMConfigOut
 * @property {string} base_url
 * @property {string} model
 * @property {number} context_length
 * @property {number} single_pass_token_limit
 * @property {number} max_concurrent_calls
 * @property {string | null} reasoning_effort
 * @property {boolean} api_key_set
 * @property {string | null} api_key_hint     - last 4 chars of the resolved key, or null
 * @property {ApiKeySource} api_key_source
 */

/**
 * Same write-only key-storage story as LLMConfigOut — see its comment.
 * llm and whisper keys are fully independent (separate keychain entry,
 * separate key file, separate env var).
 *
 * @typedef {object} WhisperConfigOut
 * @property {string} base_url
 * @property {string} model
 * @property {number} max_upload_mb
 * @property {boolean} api_key_set
 * @property {string | null} api_key_hint     - last 4 chars of the resolved key, or null
 * @property {ApiKeySource} api_key_source
 */

/**
 * @typedef {object} OutputConfigOut
 * @property {string} language
 */

/**
 * @typedef {object} StorageConfigOut
 * @property {number} retention_days   - days after a job is ADDED to this
 *   library (JobSummary.added_at, not created_at) before it's auto-deleted
 *   by the daemon's retention timer. 0 = automatic deletion is off.
 */

/**
 * @typedef {object} QaConfigOut
 * @property {boolean} web_search   - when true (default), a Q&A turn the plan step
 *   judges insufficient runs a DuckDuckGo search + page fetch to enrich the answer;
 *   when false, that step never runs at all and the model is instructed to say
 *   plainly when the material/its own knowledge don't cover something.
 */

/**
 * @typedef {object} ConfigResponse
 * @property {LLMConfigOut} llm
 * @property {WhisperConfigOut} whisper
 * @property {OutputConfigOut} output
 * @property {StorageConfigOut} storage
 * @property {QaConfigOut} qa
 * @property {string} config_path      - absolute path to tldr.yaml (read-only template)
 * @property {string} overrides_path   - absolute path to tldr.local.yaml (PATCH target)
 * @property {boolean} keychain_available - whether the OS keychain backend is actually
 *   usable (real backend, not a null/fail one) — drives the default api_key_storage
 *   choice on PATCH and whether the options page offers "OS keychain" at all.
 */

/**
 * Partial update for `llm` in PATCH /config. Only fields present in the
 * request body are applied. `api_key`/`api_key_storage` are write-only —
 * an absent or empty `api_key` leaves the currently configured key
 * untouched even if `api_key_storage` changes (the existing key is
 * migrated to the new storage instead).
 *
 * @typedef {object} LLMConfigPatch
 * @property {string} [base_url]
 * @property {string} [model]
 * @property {number} [context_length]
 * @property {number} [single_pass_token_limit]
 * @property {number} [max_concurrent_calls]
 * @property {string | null} [reasoning_effort]
 * @property {string} [api_key]              - write-only; unset/empty = unchanged
 * @property {ApiKeyStorage} [api_key_storage]  - write-only; default "keychain" when
 *   the OS keychain backend is available (see ConfigResponse.keychain_available),
 *   else "file"
 */

/**
 * Same write-only api_key/api_key_storage side channel as LLMConfigPatch —
 * see its comment.
 *
 * @typedef {object} WhisperConfigPatch
 * @property {string} [base_url]
 * @property {string} [model]
 * @property {number} [max_upload_mb]
 * @property {string} [api_key]              - write-only; unset/empty = unchanged
 * @property {ApiKeyStorage} [api_key_storage]
 */

/**
 * @typedef {object} OutputConfigPatch
 * @property {string} [language]
 */

/**
 * Same shape and behaviour as OutputConfigPatch — see its comment.
 *
 * @typedef {object} StorageConfigPatch
 * @property {number} [retention_days]   - >= 0; 0 turns automatic deletion off
 */

/**
 * @typedef {object} QaConfigPatch
 * @property {boolean} [web_search]
 */

/**
 * @typedef {object} ConfigPatchRequest
 * @property {LLMConfigPatch} [llm]
 * @property {WhisperConfigPatch} [whisper]
 * @property {OutputConfigPatch} [output]
 * @property {StorageConfigPatch} [storage]
 * @property {QaConfigPatch} [qa]
 */

/**
 * Same shape as ConfigResponse plus:
 *   - `restart_required`: true when a change (currently only
 *     `llm.max_concurrent_calls`) can't take effect on the running process
 *     and needs a daemon restart.
 *   - `api_key_verified` / `api_key_verify_error`: write-then-read-back
 *     check whenever this PATCH (re)wrote the LLM API key — the freshly-saved
 *     config is read back the same way the daemon does at call time and
 *     compared to what was saved. `api_key_verified` is true when this
 *     PATCH didn't touch the key at all (nothing to verify) or the
 *     read-back matched; `api_key_verify_error` is a redacted reason
 *     string (never the key itself) when it's false, else null. A failed
 *     verification does NOT roll back the save.
 *   - `whisper_api_key_verified` / `whisper_api_key_verify_error`: the same
 *     check, but for `whisper.api_key` — fully independent of the llm-scoped
 *     fields above (patching one section's key never affects the other's
 *     verification result).
 *
 * @typedef {ConfigResponse & {
 *   restart_required: boolean,
 *   api_key_verified: boolean,
 *   api_key_verify_error: string | null,
 *   whisper_api_key_verified: boolean,
 *   whisper_api_key_verify_error: string | null,
 * }} ConfigPatchResponse
 */

/**
 * @typedef {object} ConfigTestLLMOverrides
 * @property {string} [base_url]
 * @property {string} [model]
 * @property {string} [api_key]
 */

/**
 * Same shape as ConfigTestLLMOverrides, for `target: "whisper"`.
 *
 * @typedef {object} ConfigTestWhisperOverrides
 * @property {string} [base_url]
 * @property {string} [model]
 * @property {string} [api_key]
 */

/**
 * Empty body ({}) tests the currently saved llm config — `target` defaults
 * to "llm", preserving that exact old contract. Set `target: "whisper"`
 * (with optional `whisper` overrides) to probe the Whisper backend instead.
 *
 * @typedef {object} ConfigTestRequest
 * @property {"llm" | "whisper"} [target]
 * @property {ConfigTestLLMOverrides} [llm]
 * @property {ConfigTestWhisperOverrides} [whisper]
 */

/**
 * One step of a `target: "llm"` POST /config/test run, always in the fixed
 * order reachable → models → completion → thinking → context → translation
 * — all six always present, even when later ones are `ok: null` because an
 * earlier step failed (or the overall time budget ran out). `detail` is a
 * human-readable sentence, not a stack trace, though provider error text is
 * still relayed verbatim (truncated, key-redacted) inside it where relevant.
 *
 * @typedef {object} ConfigTestStepResult
 * @property {"reachable" | "models" | "completion" | "thinking" | "context" | "translation"} step
 * @property {boolean | null} ok
 * @property {string | null} [detail]
 */

/**
 * Aggregated proposals from a `target: "llm"` test run. `null` on any field
 * means "no suggestion" — either the step that would produce it never ran,
 * or ran and found nothing worth changing. Applying a suggestion is a
 * separate, explicit PATCH /config the caller triggers; POST /config/test
 * never writes anything itself.
 *
 * @typedef {object} ConfigTestSuggestions
 * @property {string | null} [reasoning_effort]
 * @property {number | null} [context_length]
 * @property {number | null} [single_pass_token_limit]
 */

/**
 * Always HTTP 200 — probe failures are reported in the body (never thrown)
 * since a 401/timeout/etc. IS the useful answer this endpoint exists to
 * give. Two shapes share this type:
 *
 * - `target: "whisper"`: the legacy flat shape — `step` ("models" is the
 *   only value ever reported, a transcription probe would need an audio
 *   file), `status_code`, `detail` describe the single reachability probe.
 *   `steps`/`suggestions` stay empty/default.
 * - `target: "llm"` (default): the step-by-step probe — `steps` carries one
 *   ConfigTestStepResult per stage (see its typedef) and `suggestions`
 *   aggregates whatever the run learned. Top-level `ok` reflects only the
 *   three connectivity/model steps (reachable/models/completion) —
 *   thinking/context/translation are diagnostic, not pass/fail gates for
 *   the backend being usable at all.
 *
 * `models`/`latency_ms` stay populated (model list, total wall time) for
 * both shapes. `detail` (top-level, legacy) is the provider's error message
 * verbatim (truncated to 2000 chars), with the API key itself scrubbed out
 * if it happened to be echoed back — same redaction inside every
 * ConfigTestStepResult.detail.
 *
 * @typedef {object} ConfigTestResponse
 * @property {boolean} ok
 * @property {"models" | "completion" | null} [step]
 * @property {number | null} [status_code]
 * @property {string | null} [detail]
 * @property {string[]} models
 * @property {number | null} latency_ms
 * @property {ConfigTestStepResult[]} [steps]
 * @property {ConfigTestSuggestions} [suggestions]
 */

// ---------------------------------------------------------------------------
// GET /diagnostics — a report meant to be pasted into a bug report by the
// USER themselves; the daemon never sends it anywhere. Everything here has
// already been scrubbed daemon-side (see daemon/src/api/diagnostics.py):
// non-loopback URLs replaced with a placeholder, the home directory
// replaced with "~", either API key redacted even as a fragment (the
// api_key_hint field itself is dropped outright from `config`, not just
// scrubbed — see DiagnosticsLLMConfigOut). No page title, page/video URL,
// or transcript content is ever included at all.
// ---------------------------------------------------------------------------

/**
 * Metadata for the single job requested via `?job_id=` — deliberately
 * everything BUT the content: no title, url, raw_text, or summary_md.
 * `error` is scrubbed the same way `log_tail` is.
 *
 * @typedef {object} DiagnosticsJobInfo
 * @property {string} job_id
 * @property {JobKind} kind
 * @property {JobStatus} status
 * @property {string | null} progress_stage
 * @property {string | null} error
 * @property {TranscriptSource | null} transcript_source
 */

/**
 * `LLMConfigOut` minus `api_key_hint` — dropped outright (not just
 * scrubbed) since it's 4 real characters of the configured key and
 * `api_key_set` already answers "is one configured". `base_url` is
 * redacted only if it happens to contain the raw key itself (defense in
 * depth) — a configured backend address is diagnostic-relevant, unlike a
 * page/video URL, so it's NOT replaced just for being non-loopback.
 *
 * @typedef {object} DiagnosticsLLMConfigOut
 * @property {string} base_url
 * @property {string} model
 * @property {number} context_length
 * @property {number} single_pass_token_limit
 * @property {number} max_concurrent_calls
 * @property {string | null} reasoning_effort
 * @property {boolean} api_key_set
 * @property {ApiKeySource} api_key_source
 */

/**
 * `WhisperConfigOut` minus `api_key_hint` — see `DiagnosticsLLMConfigOut`.
 *
 * @typedef {object} DiagnosticsWhisperConfigOut
 * @property {string} base_url
 * @property {string} model
 * @property {number} max_upload_mb
 * @property {boolean} api_key_set
 * @property {ApiKeySource} api_key_source
 */

/**
 * Same information as `ConfigResponse`, minus `api_key_hint` (either
 * section, dropped) and with `config_path`/`overrides_path` scrubbed of
 * the home directory (kept, not dropped — still useful without the
 * username).
 *
 * @typedef {object} DiagnosticsConfigOut
 * @property {DiagnosticsLLMConfigOut} llm
 * @property {DiagnosticsWhisperConfigOut} whisper
 * @property {OutputConfigOut} output
 * @property {StorageConfigOut} storage
 * @property {string} config_path
 * @property {string} overrides_path
 * @property {boolean} keychain_available
 */

/**
 * @typedef {object} DiagnosticsResponse
 * @property {string} daemon_version
 * @property {string} python_version
 * @property {string} platform
 * @property {HealthResponse} health
 * @property {DiagnosticsConfigOut} config
 * @property {string} log_tail          - already scrubbed; tail of the daemon's rotating log file
 * @property {Record<string, number>} job_status_summary  - status -> count
 * @property {DiagnosticsJobInfo | null} [job]  - only set when ?job_id= was passed
 */

// Marker export so editors recognise this as an ES module.
export {};
