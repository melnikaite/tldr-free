// Transcript tab controller.
//
// Responsibilities:
//   - Lazy-load the full transcript (Job.raw_text or a cached translation)
//     on first tab activation. Re-fetch when the user clicks a different
//     language chip.
//   - Render lines with [MM:SS] markers as <p data-tx-seconds="…">; the
//     existing summaryEl click handler in app.js works on these too once
//     we expose the same data-tldr-seconds attribute pattern.
//   - Poll media.currentTime via chrome.scripting.executeScript across all
//     frames (covers iframe-embedded players) every 500ms while the tab
//     is visible AND the media is playing. Highlight the matching line
//     via binary search; auto-scroll into view.
//   - Find-in-transcript: highlight query hits with <mark> inside the
//     rendered lines (see the "Search" section below).
//   - Render the displayed text as a caption overlay over the page's main
//     <video> (chosen across all frames, see lib/media-frames.js) on
//     language click. Skipped for audio-only pages.
//
// State is module-local and reset on job switch. transcript.js doesn't
// know about job lifecycle directly — app.js calls onJobChange / onTabShow.

import { daemon } from "../lib/daemon-client.js";
import { openEventStream } from "../lib/event-stream.js";
import {
  buildFrameRow,
  MOMENT_MATCH_TOLERANCE_SECONDS,
} from "../lib/frame-thumbnails.js";
import {
  cuesFromText,
  canAutoRebind,
  expectedRange,
  installCaptionsInTab,
  probeTab,
} from "../lib/media-frames.js";
import { findMatches, foldQuery, foldWithMap } from "../lib/text-search.js";
import { resolveVideoId } from "../lib/url.js";
import {
  SPEAKER_COLOURS,
  sortedTurns,
  speakerAt,
  speakerLabel,
  textWithSpeakers,
} from "../lib/speakers.js";
import { formatApproxDuration, stringifyError } from "../lib/utils.js";

/** @import { JobDetails, TranscriptResponse } from "../lib/api-types.js" */

// ---------------------------------------------------------------------------
// DOM handles + module state
// ---------------------------------------------------------------------------

const tabBtn = /** @type {HTMLButtonElement | null} */ (
  document.getElementById("tab-transcript")
);
const paneEl = /** @type {HTMLElement | null} */ (
  document.getElementById("pane-transcript")
);
const langBarEl = /** @type {HTMLElement | null} */ (
  document.getElementById("lang-bar")
);
const bodyEl = /** @type {HTMLElement | null} */ (
  document.getElementById("transcript-body")
);
const sourceNoticeEl = /** @type {HTMLElement | null} */ (
  document.getElementById("transcript-source-notice")
);
const missingBadgeEl = /** @type {HTMLElement | null} */ (
  document.getElementById("transcript-missing-badge")
);
const exportTranscriptBtn = /** @type {HTMLButtonElement | null} */ (
  document.getElementById("export-transcript-btn")
);
const diagnosticsSectionEl = /** @type {HTMLElement | null} */ (
  document.getElementById("diagnostics-section")
);
const showDiagnosticsBtn = /** @type {HTMLButtonElement | null} */ (
  document.getElementById("show-diagnostics")
);
const diagnosticsStatusEl = /** @type {HTMLElement | null} */ (
  document.getElementById("diagnostics-status")
);
const diagnosticsActionsEl = /** @type {HTMLElement | null} */ (
  document.getElementById("diagnostics-actions")
);
const copyDiagnosticsBtn = /** @type {HTMLButtonElement | null} */ (
  document.getElementById("copy-diagnostics")
);
const saveDiagnosticsBtn = /** @type {HTMLButtonElement | null} */ (
  document.getElementById("save-diagnostics")
);
const diagnosticsReportEl = /** @type {HTMLTextAreaElement | null} */ (
  document.getElementById("diagnostics-report")
);
const searchBarEl = /** @type {HTMLElement | null} */ (
  document.getElementById("transcript-search")
);
const searchInputEl = /** @type {HTMLInputElement | null} */ (
  document.getElementById("transcript-search-input")
);
const searchCountEl = /** @type {HTMLElement | null} */ (
  document.getElementById("transcript-search-count")
);
const searchPrevBtn = /** @type {HTMLButtonElement | null} */ (
  document.getElementById("transcript-search-prev")
);
const searchNextBtn = /** @type {HTMLButtonElement | null} */ (
  document.getElementById("transcript-search-next")
);
let _lastDiagnosticsText = "";

// Cache of {jobId+lang → TranscriptResponse} so re-clicking a chip
// is instant. Cleared on job switch.
/** @type {Map<string, TranscriptResponse>} */
const _textCache = new Map();

// Keys we currently have in pending state (server replied
// ``is_pending: true``). When a ``job_event("updated")`` arrives for the
// active job we flush these and refetch so the transcript appears as
// soon as the extraction / translation finishes — without the user
// having to click anything.
/** @type {Set<string>} */
const _pendingKeys = new Set();

/** @type {JobDetails | null} */
let _job = null;

/** Currently displayed language code (null = original). */
let _currentLang = null;

/** Sorted list of {sec, el} cues for binary-search highlight. */
/** @type {{ sec: number, el: HTMLElement }[]} */
let _cues = [];

/** Last highlight index — fast path for monotonic playback. */
let _lastCueIdx = -1;

/**
 * One-shot: force the NEXT ``_highlight`` call to scroll even if playback
 * is paused. Set by ``_renderLines`` — it wipes ``bodyEl`` and resets
 * ``_lastCueIdx``, which collapses the viewport back to the top of the
 * transcript. On a normal read (paused, nothing rebuilt) ``_pollOnce``
 * deliberately skips scrolling so the page doesn't get yanked out from
 * under the user — but that same "don't scroll while paused" rule also
 * hid the fact that a rebuild just happened, so after a language switch
 * (almost always done on a paused video) the highlight landed on the
 * right line while the viewport stayed stranded at the top. Set
 * unconditionally in ``_renderLines`` rather than only at its one current
 * caller (``_showLanguage``): every existing path into ``_renderLines`` —
 * direct switch, a translation finishing for the language being viewed, a
 * pending transcript resolving — is the FIRST real render of that content
 * (previously blank, a spinner, or a different language), never a rebuild
 * out from under text the user was already mid-read on, so forcing one
 * scroll after each is exactly as welcome as after an explicit switch.
 * Consumed (and cleared) by the very next ``_pollOnce`` tick; also
 * cleared by ``_startPoll`` when no source tab is found, so it can't
 * linger and fire much later once a tab finally reappears while the user
 * is calmly reading.
 */
let _scrollOnNextHighlight = false;

/**
 * While true (app.js is restoring the reader's saved scroll position, see
 * resume.js) a render does NOT arm ``_scrollOnNextHighlight`` — a paused
 * video must not yank the view away from the restored spot. Playing media
 * still auto-scrolls to the current line as usual.
 */
let _holdForcedScroll = false;

/** app.js hooks (resume.js): media samples and auto-scrolls. */
let _onMediaSample = /** @type {((s: { jobId: string, tabId: number, info: import("../lib/media-frames.js").MediaInfo }) => void) | null} */ (null);
let _onAutoScroll = /** @type {(() => void) | null} */ (null);

/** @param {boolean} on */
export function holdForcedScroll(on) {
  _holdForcedScroll = on;
  if (on) _scrollOnNextHighlight = false;
}

/** @param {typeof _onMediaSample} cb */
export function setMediaSampleListener(cb) {
  _onMediaSample = cb;
}

/** @param {typeof _onAutoScroll} cb */
export function setAutoScrollListener(cb) {
  _onAutoScroll = cb;
}

/**
 * One probe of the shown job's source media, for callers that need the
 * playback position while the transcript poll isn't running (Summary tab
 * shown). Returns null while that poll runs — it reports through the
 * media-sample listener itself — or when there's no source tab / media.
 *
 * @returns {Promise<{ jobId: string, tabId: number, info: import("../lib/media-frames.js").MediaInfo } | null>}
 */
export async function sampleSourceMedia() {
  if (!_job || _pollId !== null || _pollStarting) return null;
  if (_job.kind !== "youtube" && _job.kind !== "media") return null;
  const jobId = _job.id;
  const tabId = await _findSourceTab();
  if (tabId == null || _job?.id !== jobId) return null;
  try {
    const best = await probeTab(tabId, expectedMediaRange(), mediaTargetFrames());
    if (!best || _job?.id !== jobId) return null;
    return { jobId, tabId, info: best.info };
  } catch {
    return null;
  }
}

/** setInterval handle for the currentTime poll. */
let _pollId = /** @type {number | null} */ (null);

/** Tab id we're polling. Re-resolved per poll if it goes stale. */
let _pollTabId = /** @type {number | null} */ (null);

/**
 * Generation of poll starts. ``_startPoll`` captures it before awaiting
 * ``_findSourceTab``; ``_stopPoll`` bumps it, so a start that was in
 * flight when the poll was stopped (job switch, tab hide, media-target
 * change) finds the token changed and bails instead of installing an
 * interval for the wrong job/tab.
 */
let _pollGen = 0;
/** True while a ``_startPoll`` is awaiting its tab lookup (single-flight). */
let _pollStarting = false;

/**
 * Bumped on every ``_showLanguage`` call and every real job switch, so a
 * transcript fetch that resolves after the user moved on (other job or
 * other language) is cached but never rendered.
 */
let _viewSeq = 0;

/**
 * Where this job's media lives when it was opened from a side-panel video
 * chip (app.js sets it): that tab + frame, and the chip's duration as the
 * expected-duration fallback. null = the usual source-tab lookup (YouTube
 * tab by video id / tab by page URL). Lets a kind=youtube job from an
 * embed chip seek and caption inside the iframe instead of youtube.com.
 *
 * @typedef {{ tabId: number, frameId: number | null, duration: number | null }} MediaTarget
 * @type {MediaTarget | null}
 */
let _mediaTarget = null;

/**
 * @param {MediaTarget | null} target
 */
export function setMediaTarget(target) {
  const prev = _mediaTarget;
  _mediaTarget = target;
  const same = prev === target || (!!prev && !!target
    && prev.tabId === target.tabId && prev.frameId === target.frameId
    && prev.duration === target.duration);
  if (same) return;
  if (_pollId !== null || _pollStarting) {
    _stopPoll();
    _startPoll().catch(() => {});
  }
}

/** @returns {MediaTarget | null} */
export function getMediaTarget() {
  return _mediaTarget;
}

/** Preferred frames for probes (the chip's frame), or null for all. */
export function mediaTargetFrames() {
  return _mediaTarget && _mediaTarget.frameId != null ? [_mediaTarget.frameId] : null;
}

/** Job duration, else the chip's (before the daemon has filled it in). */
function _expectedDuration() {
  return _job?.duration_seconds || _mediaTarget?.duration || null;
}

/** Has the user clicked into this tab at least once for this job? */
let _opened = false;

// ---------------------------------------------------------------------------
// SSE listener — keep chips fresh while translations progress
//
// The daemon's translator worker emits ``job_event("translation_updated",
// {…})`` events on each chunk-progress tick and at status transitions.
// We mirror those into ``_job.transcript_translations`` and re-render the
// chips so the running spinner moves and a ``done`` chip becomes
// clickable the moment the worker finishes.
// ---------------------------------------------------------------------------

const _eventStream = openEventStream();
_eventStream.subscribe((event) => {
  if (event.type !== "job") return;
  // Translation progress / completion — owns the chip strip.
  if (event.action === "translation_updated") {
    const j = event.job;
    if (!_job || j?.id !== _job.id) return;
    const code = j.language_code;
    if (!code) return;
    const existing = _job.transcript_translations || [];
    const next = existing.filter((t) => t.language_code !== code);
    next.push({
      language_code: code,
      status: j.status,
      progress_percent: j.progress_percent ?? 0,
      error: j.error || null,
    });
    // Mutate in place so app.js's cached job reference sees the update
    // (we don't want to bother re-fetching JobDetails just for chips).
    _job.transcript_translations = next;
    _renderChips();
    _renderSourceNotice();
    _renderMissingBadge();
    _renderDiagnosticsControl();
    _syncExportButton();
    // If the just-completed translation is the language the user is
    // looking at, refetch + re-render the body. /events doesn't carry
    // the text payload itself — translation bodies can be megabytes,
    // we keep them out of the broadcast for sanity.
    if ((j.status === "done" || j.status === "partial") && _currentLang === code) {
      _textCache.delete(`${_job.id}::${code}`);
      _pendingKeys.delete(`${_job.id}::${code}`);
      _showLanguage(code).catch(() => {});
    }
    return;
  }
  // Job state change (extraction → ready → summarizing → done). If we're
  // sitting on a pending transcript for THIS job, the extraction might
  // have just finished — refetch. set_extracted (raw_text saved) and
  // mark_done both publish job_event("updated"); the first event after
  // each is enough to flip a pending view into a live one.
  if (event.action === "updated") {
    const j = event.job;
    if (!_job || j?.id !== _job.id) return;
    if (_pendingKeys.size > 0) {
      // Snapshot + clear: we may add the key back if it's still pending
      // on the next response; otherwise the pending state ends here.
      const keys = [..._pendingKeys];
      _pendingKeys.clear();
      for (const key of keys) _textCache.delete(key);
      // Refetch the currently-displayed language so the body refreshes
      // for the user without them having to click anything.
      if (paneEl?.classList.contains("tab-pane--active") && _opened) {
        _showLanguage(_currentLang).catch(() => {});
      }
      return;
    }
    // Self-heal: text is rendered but polling didn't start (source tab
    // wasn't open when we first tried) — retry inject + poll. Idempotent:
    // _injectCaptionsIntoTab replaces the prior overlay; _startPoll is a no-op when _pollId is set.
    if (
      _opened
      && _cues.length > 0
      && _pollId === null
      && paneEl?.classList.contains("tab-pane--active")
    ) {
      const key = `${_job.id}::${_currentLang ?? ""}`;
      const data = _textCache.get(key);
      if (data && data.text) {
        _injectCaptionsIntoTab(data).catch(() => {});
        _startPoll();
      }
    }
  }
});

// ---------------------------------------------------------------------------
// Public API — called by app.js
// ---------------------------------------------------------------------------

/**
 * Notify that the active job changed. Resets cache + state when the job
 * id actually changed; for in-place patches (title fill-in, summary done,
 * etc.) we keep the user's transcript view intact and only refresh chips
 * from the new merged data.
 *
 * @param {JobDetails | null} job
 */
export function setJob(job) {
  const sameJob = !!(_job && job && _job.id === job.id);
  if (!sameJob) {
    // Real switch — tear down everything.
    _stopPoll();
    _viewSeq++;
    _scrollOnNextHighlight = false;
    // _mediaTarget is deliberately NOT reset here: app.js calls
    // setMediaTarget for the new job (via _syncChipsToJob) BEFORE setJob.
    _textCache.clear();
    _captionsData = null;
    _boundFrameUrl = null;
    _pendingKeys.clear();
    _cues = [];
    _lastCueIdx = -1;
    _opened = false;
    _currentLang = null;
    // A query never survives a job switch — a library hand-over is
    // re-applied by app.js right after this call (setSearchQuery).
    _clearSearch();
  }
  _job = job;
  _syncTabVisibility();
  // Keep the export icon in step even when the pane isn't visible right
  // now (e.g. a job switch while the Summary tab is showing) — a stale
  // "enabled" button from the PREVIOUS job must not survive a real switch.
  _syncExportButton();
  if (!paneEl?.classList.contains("tab-pane--active") || !_shouldShowTab()) return;
  if (!sameJob) {
    // Re-open for the new job (fetches transcript, kicks polling, renders chips).
    _open().catch((err) => console.warn("[TLDR] transcript open failed:", err));
    return;
  }
  // Same job, just patched fields — re-render chips off the new data
  // without re-fetching the body.
  _renderChips();
  _renderSourceNotice();
  _renderMissingBadge();
  _renderDiagnosticsControl();
  _syncExportButton();
  _relabelSpeakers();
}

/**
 * Notify that the user switched to the transcript tab. First call for a
 * job triggers the lazy fetch + render; without a job it renders the
 * "Process this page" entry point.
 */
export function onTabShow() {
  if (!_shouldShowTab()) return;
  // ``_open`` handles both states — with a job it lazy-loads the
  // transcript, without one it renders the no-job button.
  _open().catch((err) => console.warn("[TLDR] transcript open failed:", err));
}

/**
 * Notify that the user switched away from the transcript tab. Stops the
 * currentTime poll so we don't burn CPU on tab-script roundtrips.
 */
export function onTabHide() {
  _stopPoll();
}

// ---------------------------------------------------------------------------
// Visibility
// ---------------------------------------------------------------------------

function _shouldShowTab() {
  // No job yet → still show the tab so the user can kick off processing
  // from here without going to the Summary tab first. The body renders a
  // "Process this page" prompt in that case.
  if (!_job) return true;
  // Job exists — show only for timed media. Pages / PDFs have extracted
  // text but no [MM:SS] structure, and the Summary tab already shows
  // everything useful for them.
  return _job.kind === "youtube" || _job.kind === "media";
}

function _syncTabVisibility() {
  // The find bar exists only for a real job with a transcript — the
  // no-job "Process this page" state has nothing to search.
  searchBarEl?.classList.toggle("hidden", !canSearch());
  if (!tabBtn) return;
  tabBtn.classList.toggle("hidden", !_shouldShowTab());
}

// Run visibility sync once on module init: when the sidepanel boots
// without an active job (most common case — user just opened the
// browser), ``setJob`` never gets called and the tab button stays
// stuck with the ``hidden`` class from the HTML. Without this the
// "Process this page" entry point is unreachable.
_syncTabVisibility();
// Replace the HTML default placeholder ("Open this tab to load…") with
// the no-job entry point UI so the user sees an actionable button the
// first time they click into the Transcript tab — even before any
// setJob / onTabShow call has fired (e.g. on cold sidepanel open).
if (!_job) _renderNoJobState();

// ---------------------------------------------------------------------------
// Open / render
// ---------------------------------------------------------------------------

async function _open() {
  if (!_job) {
    _renderNoJobState();
    return;
  }
  _opened = true;
  // Default to the job's source language; null falls back to "original"
  // (which the daemon serves as Job.raw_text directly).
  const initialLang = _currentLang ?? _job.transcript_language ?? null;
  await _showLanguage(initialLang);
}

/**
 * Render the "no job for this tab" state on the Transcript pane: empty
 * language bar + a single "Process this page" button.
 *
 * Clicking the button sends ``summarize-active-tab`` to background.js,
 * which kicks off the full pipeline (extract + summarize). After that
 * the regular tab-follow + SSE plumbing picks the new job up and turns
 * the placeholder into a live pending → text view via the existing
 * job-updated event handler.
 *
 * Same message as the Summary tab's "Summarize this page" button — we
 * don't have a separate "transcribe-only" pipeline path (Whisper is the
 * slow part either way; saving the summary step would only shave ~10%
 * of total time and would require a new endpoint, schema field, and
 * state machine).
 */
function _renderNoJobState() {
  if (!bodyEl) return;
  if (langBarEl) langBarEl.innerHTML = "";
  _renderSourceNotice();
  _renderMissingBadge();
  _renderDiagnosticsControl();
  _syncExportButton();
  bodyEl.innerHTML = `
    <div class="placeholder-block">
      <p class="muted small">No transcript yet — process this page to extract one.</p>
      <button class="summarize-btn" id="transcript-process-btn" type="button">Process this page</button>
    </div>
  `;
  const btn = /** @type {HTMLButtonElement | null} */ (
    document.getElementById("transcript-process-btn")
  );
  if (!btn) return;
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    btn.textContent = "Starting…";
    try {
      const win = await chrome.windows.getCurrent();
      await chrome.runtime.sendMessage({ type: "summarize-active-tab", windowId: win.id });
    } catch (err) {
      bodyEl.innerHTML = `<p class="placeholder">Couldn't start: ${stringifyError(err)}</p>`;
    }
  });
}

/**
 * Render the transcript for ``lang`` (null = original). Fetches from the
 * daemon (or in-memory cache), populates body + chips, kicks off polling.
 *
 * Pending responses (raw_text not extracted yet, or translation in
 * flight) get a placeholder. The key is added to ``_pendingKeys`` so the
 * SSE listener auto-refetches on the next job_event for this job.
 *
 * @param {string | null} lang
 */
async function _showLanguage(lang) {
  if (!_job || !bodyEl) return;

  const seq = ++_viewSeq;
  const job = _job;
  _currentLang = lang;
  _renderChips();
  _renderSourceNotice();
  _renderMissingBadge();
  _renderDiagnosticsControl();
  _syncExportButton();

  const key = `${_job.id}::${lang ?? ""}`;
  let data = _textCache.get(key);
  if (!data) {
    bodyEl.innerHTML = `<div class="transcript-translating"><div class="spinner"></div><p>Loading transcript…</p></div>`;
    try {
      data = await daemon.getTranscript(job.id, lang ?? undefined);
    } catch (err) {
      if (seq !== _viewSeq || _job?.id !== job.id || _currentLang !== lang) return;
      bodyEl.innerHTML = `<p class="placeholder">Couldn't load transcript: ${stringifyError(err)}</p>`;
      _syncExportButton();
      return;
    }
    // Cache under the key it was requested for (still valid for that
    // job/lang), but only render if the view hasn't moved on meanwhile.
    _textCache.set(key, data);
    if (seq !== _viewSeq || _job?.id !== job.id || _currentLang !== lang) return;
  }

  // Pending = extraction or translation still in flight. Show a
  // placeholder; the SSE listener above refetches when the job updates.
  if (data.is_pending || !data.text) {
    _pendingKeys.add(key);
    const label = data.is_original
      ? "Waiting for transcript to be extracted…"
      : "Translating — chip in the language bar shows progress…";
    bodyEl.innerHTML = `<div class="transcript-translating"><div class="spinner"></div><p>${label}</p></div>`;
    // Don't start polling / inject captions until we actually have text.
    _stopPoll();
    _syncExportButton();
    return;
  }

  _renderLines(data.text);
  _syncExportButton();
  // Fire-and-forget, same pattern as app.js's _attachMomentAffordances:
  // never blocks the text render, and _cues-identity guard inside makes a
  // stale in-flight call from a since-superseded render a no-op.
  _renderMomentFindings().catch((err) =>
    console.warn("[TLDR] moment finding render failed:", err),
  );
  _injectCaptionsIntoTab(data).catch((err) =>
    console.warn("[TLDR] caption injection failed:", err),
  );
  // Resume / start polling so the line highlight follows playback.
  _startPoll();
}

/**
 * Whether ``sec`` falls inside any of ``_job.low_confidence_ranges``
 * (inclusive both ends) — see JobDetails.low_confidence_ranges
 * (api-types.js) / workers.transcribe._restore_unresolved_windows
 * (daemon). Ranges are time-based, so this applies unchanged whatever
 * language _renderLines is currently rendering.
 * @param {number} sec
 * @returns {boolean}
 */
function _isLowConfidence(sec) {
  const ranges = _job?.low_confidence_ranges;
  if (!ranges || !ranges.length) return false;
  return ranges.some((r) => sec >= r.start_seconds && sec <= r.end_seconds);
}

/**
 * Standalone marker for one ``JobDetails.missing_ranges`` span (see
 * daemon ``api.jobs._derive_missing_ranges`` /
 * ``workers.transcribe.TranscribeDiagnostics.record_missing_span``) — a
 * stretch where the coverage recheck never resolved AND the first pass
 * produced no text at all. Deliberately a DIFFERENT element from the
 * ``.tx-low-mark`` "⚠" flag: that one decorates a cue whose (unreliable)
 * text IS there; this one has no cue to decorate at all, so it's its own
 * inserted block between the surrounding lines, visually distinct (see
 * ``.tx-gap-mark`` in style.css) so a reader can tell "shaky text" apart
 * from "nothing was recognized here".
 * @param {{start_seconds: number, end_seconds: number}} range
 * @returns {HTMLElement}
 */
function _buildMissingGapElement(range) {
  const div = document.createElement("div");
  div.className = "tx-gap-mark";
  const duration = Math.max(0, range.end_seconds - range.start_seconds);
  div.textContent = `— ${formatApproxDuration(duration)} not recognized —`;
  div.title =
    "Speech was likely here, but nothing could be transcribed for this stretch.";
  div.setAttribute("role", "note");
  return div;
}

/**
 * Standalone marker for one ``JobDetails.non_speech_ranges`` span (see
 * daemon ``api.jobs._derive_non_speech_ranges`` /
 * ``workers.transcribe.TranscribeDiagnostics.record_non_speech_span``) —
 * a stretch where voice-activity detection positively confirmed no
 * speech AND the audio was loud enough to likely be music or some other
 * non-speech sound. Its own element and class (``.tx-music-mark``, NOT
 * ``.tx-gap-mark``) with a deliberately calmer visual treatment than the
 * "not recognized" marker: this is normal content the model correctly
 * had nothing to transcribe, not a failure to flag. The tooltip is
 * careful not to claim the model identified music specifically — all we
 * actually know is "no speech, and loud enough to not be silence".
 * @param {{start_seconds: number, end_seconds: number}} range
 * @returns {HTMLElement}
 */
function _buildNonSpeechGapElement(range) {
  const div = document.createElement("div");
  div.className = "tx-music-mark";
  const duration = Math.max(0, range.end_seconds - range.start_seconds);
  div.textContent = `— ${formatApproxDuration(duration)} music —`;
  div.title =
    "No speech was detected here, and the audio was loud enough to be " +
    "music or some other non-speech sound.";
  div.setAttribute("role", "note");
  return div;
}

// ---------------------------------------------------------------------------
// Moment findings (JobDetails.moment_findings) — the same summary-time
// visual findings the Summary tab renders (see app.js's
// _attachMomentAffordances). Time-based like low_confidence_ranges above,
// so they apply unchanged whatever language _renderLines is currently
// showing — same reasoning, same "just re-check on every render" approach
// rather than a one-off render tied to a specific language.
// ---------------------------------------------------------------------------

/**
 * Attach each stored `MomentFinding`'s frame (see api-types.js) under the
 * transcript line whose timestamp is nearest it, within
 * `MOMENT_MATCH_TOLERANCE_SECONDS`. Reuses `buildFrameRow` — the same
 * renderer the Summary tab and QA frames use — instead of a second one.
 * No-op for jobs without findings or before `_cues` has been built.
 *
 * Called fresh every time `_renderLines` rebuilds the body (job switch,
 * language switch, lazy first activation) — there's nothing to tear down
 * on its own: the next `_renderLines` call wipes `bodyEl.innerHTML` (and
 * reassigns `_cues` to a new array) before this would run again, so
 * there's no separate cleanup path and no way to duplicate a row.
 */
async function _renderMomentFindings() {
  if (!_job || !bodyEl) return;
  const findings = (_job.moment_findings || []).filter((f) => f.frame_url);
  if (findings.length === 0 || _cues.length === 0) return;
  // Snapshot before the await — if the job switches or the language
  // re-renders while this is in flight, `_renderLines` reassigns `_cues`
  // to a brand new array, so this identity check catches it and we bail
  // instead of inserting a frame after a detached line from a stale render.
  const cuesSnapshot = _cues;
  const base = await daemon.baseUrl();
  if (_cues !== cuesSnapshot) return;

  for (const finding of findings) {
    const cue = _nearestCue(finding.seconds);
    if (!cue) continue;
    const ref = {
      seconds: finding.seconds,
      timecode: finding.timecode,
      phrase: finding.phrase,
      frame_url: /** @type {string} */ (finding.frame_url),
    };
    const row = buildFrameRow(_job, [ref], base);
    row.classList.add("look-frame-row");
    // The finding's own prose never becomes visible text here (the
    // transcript line already has its own words) — only alt/title, same
    // as the Summary tab's rendering of the identical data.
    const img = row.querySelector("img");
    if (img) {
      img.alt = finding.finding;
      img.title = finding.finding;
    }
    cue.el.insertAdjacentElement("afterend", row);
  }
}

/**
 * Nearest cue (by `.sec`) to `seconds`, within
 * `MOMENT_MATCH_TOLERANCE_SECONDS` — same nearest-neighbor rule as app.js's
 * `_nearestMoment`, just searching transcript cues instead of markers.
 *
 * @param {number} seconds
 * @returns {{ sec: number, el: HTMLElement } | null}
 */
function _nearestCue(seconds) {
  let best = null;
  let bestDist = Infinity;
  for (const cue of _cues) {
    const dist = Math.abs(cue.sec - seconds);
    if (dist <= MOMENT_MATCH_TOLERANCE_SECONDS && dist < bestDist) {
      best = cue;
      bestDist = dist;
    }
  }
  return best;
}

/**
 * Parse [MM:SS] markers out of ``rawText`` and render one <p> per line
 * with ``data-tx-seconds`` for binary-search lookup. Lines without a
 * leading marker are rendered as continuation paragraphs (no anchor).
 *
 * @param {string} rawText
 */
function _renderLines(rawText) {
  if (!bodyEl) return;
  bodyEl.innerHTML = "";
  _cues = [];
  _lastCueIdx = -1;
  // See _scrollOnNextHighlight's own doc comment.
  _scrollOnNextHighlight = !_holdForcedScroll;

  // The transcript shape from build_marked_text is one [MM:SS] (or
  // [HH:MM:SS]) marker per line, followed by the bucket's text. Split
  // on newlines and parse the leading marker.
  const lines = rawText.split(/\r?\n/);
  const re = /^\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]\s*(.*)$/;
  const frag = document.createDocumentFragment();
  // Genuine transcription holes (JobDetails.missing_ranges — see
  // _buildMissingGapElement's doc comment) AND confirmed non-speech spans
  // (JobDetails.non_speech_ranges — see _buildNonSpeechGapElement's doc
  // comment) have no segment of their own to decorate, so they're spliced
  // in as standalone elements positioned by TIME rather than rendered
  // alongside any one line. Merged into ONE sorted list (each entry
  // remembering which builder produced it) so a single forward pointer can
  // consume them together as we pass each timestamped line below — the two
  // source lists never overlap each other (a VAD-confirmed-empty span is
  // either "missing" or "non-speech", never both — see
  // _restore_unresolved_windows on the daemon side), so a stable sort by
  // start_seconds alone is enough; the walk never needs to look back.
  const gaps = [
    ...(_job?.missing_ranges || []).map((r) => ({
      ...r,
      build: _buildMissingGapElement,
    })),
    ...(_job?.non_speech_ranges || []).map((r) => ({
      ...r,
      build: _buildNonSpeechGapElement,
    })),
  ].sort((a, b) => a.start_seconds - b.start_seconds);
  let gapIdx = 0;
  // Speaker headings: plain divs between lines, never cues.
  const turns = sortedTurns(_job);
  /** @type {number | null} */
  let lastSpeaker = null;
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const m = re.exec(trimmed);
    const p = document.createElement("p");
    p.className = "tx-line";
    if (m) {
      const h = m[1] ? Number(m[1]) : 0;
      const mm = Number(m[2]);
      const ss = Number(m[3]);
      const sec = h * 3600 + mm * 60 + ss;
      // Any gap that starts before this line's own timestamp belongs
      // strictly earlier in the timeline — splice it in now, before this
      // line, rather than after (covers a gap before the very first line
      // too, since gapIdx starts at 0).
      while (gapIdx < gaps.length && gaps[gapIdx].start_seconds < sec) {
        frag.appendChild(gaps[gapIdx].build(gaps[gapIdx]));
        gapIdx++;
      }
      const spk = turns.length ? speakerAt(turns, sec) : null;
      if (spk !== null && spk !== lastSpeaker) {
        frag.appendChild(_buildSpeakerHeading(spk));
        lastSpeaker = spk;
      }
      p.dataset.txSeconds = String(sec);
      // Make the marker clickable to seek — reuse the same click handler
      // pattern as the summary timecode links so app.js handles it.
      const a = document.createElement("a");
      a.className = "tx-mark";
      a.href = _seekHref(sec);
      a.dataset.tldrSeconds = String(sec);
      _setTimecodeTarget(a);
      a.target = "_blank";
      a.rel = "noopener";
      a.textContent = `[${m[0].slice(1, m[0].indexOf("]"))}]`;
      p.appendChild(a);
      p.appendChild(document.createTextNode(" "));
      p.appendChild(_buildTextSpan(m[4] || ""));
      if (_isLowConfidence(sec)) {
        const flag = document.createElement("span");
        flag.className = "tx-low-mark";
        flag.textContent = "⚠";
        flag.title =
          "This stretch was hard to make out — treat it as low-confidence, not exact.";
        flag.setAttribute("aria-label", "Low-confidence transcription");
        p.appendChild(flag);
      }
    } else {
      p.appendChild(_buildTextSpan(trimmed));
    }
    frag.appendChild(p);
  }
  // Any remaining gap starts at/after the last timestamped line (the
  // "after the last segment" case) — nothing left to splice it in front
  // of, so it goes at the very end.
  while (gapIdx < gaps.length) {
    frag.appendChild(gaps[gapIdx].build(gaps[gapIdx]));
    gapIdx++;
  }
  bodyEl.appendChild(frag);

  // Build cue index for highlight lookup.
  for (const el of bodyEl.querySelectorAll("p.tx-line[data-tx-seconds]")) {
    const sec = Number(/** @type {HTMLElement} */ (el).dataset.txSeconds);
    if (Number.isFinite(sec)) {
      _cues.push({ sec, el: /** @type {HTMLElement} */ (el) });
    }
  }
  // Defensive sort — build_marked_text already emits in order but bad
  // input shouldn't break the binary search invariant.
  _cues.sort((a, b) => a.sec - b.sec);
  _onLinesRendered();
}

// ---------------------------------------------------------------------------
// Speaker headings + rename
// ---------------------------------------------------------------------------

/**
 * Heading shown where the speaker changes. Not a cue: no data-tx-seconds,
 * no .tx-line, so search / highlight / resume skip it.
 * @param {number} id
 * @returns {HTMLElement}
 */
function _buildSpeakerHeading(id) {
  const div = document.createElement("div");
  div.className = `tx-speaker tx-speaker--c${id % SPEAKER_COLOURS}`;
  div.dataset.speaker = String(id);
  div.appendChild(_buildSpeakerButton(id));
  return div;
}

/** @param {number} id */
function _buildSpeakerButton(id) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "tx-speaker-name";
  btn.title = "Rename speaker";
  btn.textContent = speakerLabel(id, _job?.speakers);
  btn.addEventListener("click", () => {
    const heading = btn.parentElement;
    if (heading) _startSpeakerRename(heading, id);
  });
  return btn;
}

/** Refresh every heading's label in place; skips one being edited. */
function _relabelSpeakers() {
  if (!bodyEl) return;
  for (const el of bodyEl.querySelectorAll(".tx-speaker[data-speaker] > button.tx-speaker-name")) {
    const heading = /** @type {HTMLElement} */ (el.parentElement);
    const label = speakerLabel(Number(heading.dataset.speaker), _job?.speakers);
    if (el.textContent !== label) el.textContent = label;
  }
}

/**
 * Swap the heading's button for an input. Enter / blur saves, Escape
 * cancels, empty clears the name.
 * @param {HTMLElement} heading
 * @param {number} id
 */
function _startSpeakerRename(heading, id) {
  const btn = heading.querySelector("button.tx-speaker-name");
  if (!btn || !_job) return;
  heading.querySelector(".tx-speaker-error")?.remove();
  const jobId = _job.id;
  const current = _job.speakers?.find((s) => s.id === id)?.name ?? "";
  const input = document.createElement("input");
  input.type = "text";
  input.className = "tx-speaker-input";
  input.maxLength = 80;
  input.value = current;
  input.placeholder = `Speaker ${id + 1}`;
  input.setAttribute("aria-label", "Speaker name");
  let done = false;

  /** Put a fresh button back (label from current job data). */
  const restore = () => {
    const fresh = _buildSpeakerButton(id);
    input.replaceWith(fresh);
    return fresh;
  };

  /**
   * @param {boolean} save
   * @param {boolean} [refocus] - false on blur, so focus stays where the user went
   */
  const finish = async (save, refocus = true) => {
    if (done) return; // Enter then blur
    done = true;
    const name = input.value.trim();
    if (!save || name === current.trim()) {
      const btnBack = restore();
      if (refocus) btnBack.focus();
      return;
    }
    // Optimistic label while the request is in flight.
    const fresh = restore();
    fresh.textContent = name || `Speaker ${id + 1}`;
    fresh.disabled = true;
    try {
      const resp = await daemon.renameSpeakers(jobId, { [String(id)]: name || null });
      if (_job?.id !== jobId) return; // job switched meanwhile
      _job = { ..._job, speakers: resp.speakers };
      fresh.disabled = false;
      if (refocus && document.activeElement === document.body) fresh.focus();
      _relabelSpeakers();
    } catch (err) {
      if (_job?.id !== jobId || !fresh.isConnected) return;
      fresh.disabled = false;
      fresh.textContent = speakerLabel(id, _job?.speakers);
      const note = document.createElement("span");
      note.className = "tx-speaker-error lang-error";
      note.setAttribute("role", "alert");
      note.textContent = `Rename failed: ${stringifyError(err)}`;
      heading.appendChild(note);
    }
  };

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      finish(true);
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      finish(false);
    }
  });
  input.addEventListener("blur", () => finish(true, false));
  btn.replaceWith(input);
  input.focus();
  input.select();
}

/**
 * The searchable part of a line: just its spoken text, never the [MM:SS]
 * marker, the ⚠ flag, or any interleaved frame/gap row. Find-in-transcript
 * only ever rewrites the children of these spans, so the rest of the line
 * (seek link, data-tx-seconds, _cues element identity) is never touched.
 *
 * @param {string} text
 */
function _buildTextSpan(text) {
  const span = document.createElement("span");
  span.className = "tx-text";
  span.textContent = text;
  return span;
}

/**
 * Build the href used for the line's seek link. For YouTube we use the
 * canonical ``youtube.com/watch?v=…&t=Ns`` form; for media the page URL
 * with ``#t=N`` fragment. Same logic as ``markdown.js`` ``replaceInTextNode``.
 *
 * @param {number} seconds
 */
function _seekHref(seconds) {
  if (!_job) return "#";
  // ``resolveVideoId`` also parses the URL — important during the window
  // between job creation and the first set_extracted (which writes
  // ``video_id`` on the row). Without this fallback the transcript
  // renders during processing with hrefs like ``#`` that the click
  // handler can't seek, so anchors fall through to the generic
  // external-link handler which opens a *new* tab.
  const videoId = resolveVideoId(_job);
  if (videoId) {
    return `https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}&t=${seconds}s`;
  }
  if (_job.kind === "media" && _job.url) {
    const u = _job.url;
    const i = u.indexOf("#");
    return `${i === -1 ? u : u.slice(0, i)}#t=${seconds}`;
  }
  return "#";
}

/**
 * Tag a seek anchor with the same dataset keys the sidepanel click
 * handler expects (data-tldr-video-id / data-tldr-media-page-url).
 *
 * @param {HTMLElement} a
 */
function _setTimecodeTarget(a) {
  if (!_job) return;
  const videoId = resolveVideoId(_job);
  if (videoId) {
    a.dataset.tldrVideoId = videoId;
  } else if (_job.kind === "media" && _job.url) {
    a.dataset.tldrMediaPageUrl = _job.url;
  }
}

// ---------------------------------------------------------------------------
// Site-captions provenance notice (Job.transcript_source === "site_captions")
// ---------------------------------------------------------------------------

/**
 * Fills/hides ``#transcript-source-notice`` when the transcript came from
 * the site's own subtitle track (``TranscriptSource.SITE_CAPTIONS`` —
 * daemon/src/api/schemas.py, fetched by ``workers.youtube.download_subtitles``
 * for non-YouTube media jobs). Unlike Whisper or YouTube's own caption
 * tracks, a generic site's captions are an unknown quantity: some sites
 * serve auto-translated or slightly desynced tracks, and there is no
 * reliable signal to detect that automatically — so this just surfaces the
 * provenance and lets the user judge. Hidden for every other source.
 */
function _renderSourceNotice() {
  if (!sourceNoticeEl) return;
  if (_job?.transcript_source !== "site_captions") {
    sourceNoticeEl.classList.add("hidden");
    sourceNoticeEl.textContent = "";
    return;
  }
  sourceNoticeEl.textContent =
    "Transcript from this site's own subtitles (not machine-transcribed) — " +
    "occasionally auto-translated or out of sync on some sites.";
  sourceNoticeEl.classList.remove("hidden");
}

/**
 * Fills/hides ``#transcript-missing-badge`` — the summary-level counterpart
 * to the per-gap ``.tx-gap-mark`` markers in the body: one number the user
 * can see without scrolling through the whole transcript. Sourced from
 * ``JobDetails.transcript_missing_seconds`` (daemon
 * ``workers/transcribe.py``'s coverage check), not from summing
 * ``missing_ranges`` client-side — the daemon's figure also includes any
 * span that isn't its own contiguous range for other reasons, so this is
 * the authoritative total. Hidden whenever the value is null/0 (every
 * non-Whisper job, every fully-resolved Whisper transcript, and every job
 * predating this diagnostic).
 */
function _renderMissingBadge() {
  if (!missingBadgeEl) return;
  const seconds = _job?.transcript_missing_seconds;
  if (!seconds || seconds <= 0) {
    missingBadgeEl.classList.add("hidden");
    missingBadgeEl.textContent = "";
    return;
  }
  missingBadgeEl.textContent = `${formatApproxDuration(seconds)} not recognized`;
  missingBadgeEl.title =
    "Whisper couldn't reliably transcribe part of this recording — see the " +
    "marked gaps below for exactly where.";
  missingBadgeEl.classList.remove("hidden");
}

// ---------------------------------------------------------------------------
// Whisper diagnostic record (GET /jobs/{id}/diagnostics) — a persisted,
// non-sensitive record of the chunking decision + every coverage-recheck
// verdict for a Whisper-transcribed job, so a bad result can be handed to
// someone else without them reading rotating daemon logs by hand. See
// storage/migrations.py's v10 and workers/transcribe.TranscribeDiagnostics
// on the daemon side.
// ---------------------------------------------------------------------------

/**
 * Shows/hides ``#diagnostics-section`` — only ever populated for a
 * Whisper-transcribed job (``TranscriptSource.WHISPER`` — every other
 * source never writes ``Job.diagnostics_json``). Resets any previously
 * fetched report so switching jobs (or re-rendering the same one) never
 * shows stale content from a different job under a fresh "View" click.
 */
function _renderDiagnosticsControl() {
  if (!diagnosticsSectionEl) return;
  if (_job?.transcript_source !== "whisper") {
    diagnosticsSectionEl.classList.add("hidden");
    return;
  }
  diagnosticsSectionEl.classList.remove("hidden");
  _lastDiagnosticsText = "";
  if (diagnosticsStatusEl) diagnosticsStatusEl.textContent = "";
  diagnosticsActionsEl?.classList.add("hidden");
  if (diagnosticsReportEl) {
    diagnosticsReportEl.value = "";
    diagnosticsReportEl.classList.add("hidden");
  }
}

showDiagnosticsBtn?.addEventListener("click", async () => {
  if (!_job) return;
  const jobId = _job.id;
  if (diagnosticsStatusEl) {
    diagnosticsStatusEl.textContent = "Fetching…";
    diagnosticsStatusEl.className = "hint";
  }
  diagnosticsActionsEl?.classList.add("hidden");
  diagnosticsReportEl?.classList.add("hidden");
  try {
    const report = await daemon.getJobDiagnostics(jobId);
    // Switched job meanwhile — don't attach A's report to B's section.
    if (_job?.id !== jobId) return;
    if (!report.available) {
      if (diagnosticsStatusEl) {
        diagnosticsStatusEl.textContent = "No diagnostics were recorded for this job.";
        diagnosticsStatusEl.className = "hint";
      }
      return;
    }
    _lastDiagnosticsText = JSON.stringify(report, null, 2);
    if (diagnosticsReportEl) {
      diagnosticsReportEl.value = _lastDiagnosticsText;
      diagnosticsReportEl.classList.remove("hidden");
    }
    diagnosticsActionsEl?.classList.remove("hidden");
    if (diagnosticsStatusEl) {
      diagnosticsStatusEl.textContent =
        "Nothing is sent anywhere — review it, then copy or save it yourself.";
      diagnosticsStatusEl.className = "hint";
    }
  } catch (err) {
    if (_job?.id !== jobId) return;
    if (diagnosticsStatusEl) {
      diagnosticsStatusEl.textContent = `Failed to fetch diagnostics: ${stringifyError(err)}`;
      diagnosticsStatusEl.className = "hint err";
    }
  }
});

copyDiagnosticsBtn?.addEventListener("click", async () => {
  if (!_lastDiagnosticsText || !diagnosticsStatusEl) return;
  try {
    await navigator.clipboard.writeText(_lastDiagnosticsText);
    diagnosticsStatusEl.textContent = "Copied to clipboard.";
    diagnosticsStatusEl.className = "hint ok";
  } catch (err) {
    diagnosticsStatusEl.textContent = `Copy failed: ${stringifyError(err)}`;
    diagnosticsStatusEl.className = "hint err";
  }
});

saveDiagnosticsBtn?.addEventListener("click", () => {
  if (!_lastDiagnosticsText || !_job) return;
  const blob = new Blob([_lastDiagnosticsText], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `tldr-diagnostics-${_job.id}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

// ---------------------------------------------------------------------------
// Export the currently-selected language's transcript (Phase 5a). No new
// endpoint: GET /jobs/{id}/transcript?lang= (daemon.getTranscript) already
// serves exactly the text this tab has on screen — the same call
// _showLanguage() makes to populate the body, cached in ``_textCache`` under
// the same ``${jobId}::${lang}`` key. Deliberately no picker: the selected
// chip (``_currentLang``) already states what the user wants, same as the
// library's export flow only ever exports what's currently selected.
// ---------------------------------------------------------------------------

/**
 * Enable/disable + show/hide ``#export-transcript-btn`` from current module
 * state. Hidden entirely when there's no job or the tab wouldn't show
 * anyway (mirrors ``_syncTabVisibility``); shown-but-disabled while the
 * currently-selected language has no usable text yet (still loading,
 * pending translation, or a fetch error) so the icon is never a dead click.
 */
function _syncExportButton() {
  if (!exportTranscriptBtn) return;
  if (!_job || !_shouldShowTab()) {
    exportTranscriptBtn.classList.add("hidden");
    exportTranscriptBtn.disabled = true;
    return;
  }
  exportTranscriptBtn.classList.remove("hidden");
  const key = `${_job.id}::${_currentLang ?? ""}`;
  const data = _textCache.get(key);
  exportTranscriptBtn.disabled = !data || !data.text;
}

/**
 * Turn arbitrary job-title text into a filename-safe fragment: strip
 * characters that are illegal (or awkward) in a filename on any of
 * Windows/macOS/Linux plus control characters, collapse the resulting
 * whitespace to single hyphens, and cap the length so one very long title
 * can't produce an unwieldy filename. Deliberately keeps non-ASCII letters
 * (Cyrillic, CJK, …) intact — titles and transcripts here are routinely
 * non-English, and forcing ASCII would turn every non-Latin title into the
 * same fallback.
 *
 * @param {string} text
 * @returns {string}
 */
function _safeFilenamePart(text) {
  const cleaned = text
    .replace(/[\u0000-\u001f<>:"/\\|?*]+/g, " ")
    .trim()
    .replace(/\s+/g, "-");
  return cleaned.slice(0, 80) || "transcript";
}

exportTranscriptBtn?.addEventListener("click", () => {
  if (!_job || exportTranscriptBtn.disabled) return;
  const key = `${_job.id}::${_currentLang ?? ""}`;
  const data = _textCache.get(key);
  if (!data || !data.text) return; // shouldn't happen — button is disabled until this is set
  const langPart = (data.language_code || _currentLang || "original").toLowerCase();
  const titlePart = _safeFilenamePart(_job.title || _job.id);
  const blob = new Blob([textWithSpeakers(data.text, _job)], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `tldr-transcript-${titlePart}-${langPart}.txt`;
  a.click();
  URL.revokeObjectURL(url);
});

// ---------------------------------------------------------------------------
// Language chips
// ---------------------------------------------------------------------------

function _renderChips() {
  if (!langBarEl || !_job) return;
  langBarEl.innerHTML = "";

  const source = _job.transcript_language;
  const cached = (_job.transcript_translations || []).filter(
    (t) =>
      t.status === "done" ||
      t.status === "partial" ||
      t.status === "running" ||
      t.status === "failed",
  );

  // Source language chip (original; always present even when null — UI
  // shows "Original" without a code).
  const srcCode = source || "original";
  const srcLabel = source ? source.toUpperCase() : "Original";
  langBarEl.appendChild(
    _makeChip({
      code: source || null,
      label: srcLabel,
      status: "done",
      current: (_currentLang ?? source ?? null) === (source ?? null),
    }),
  );

  for (const t of cached) {
    if (t.language_code === source) continue; // already shown
    langBarEl.appendChild(
      _makeChip({
        code: t.language_code,
        label: t.language_code.toUpperCase(),
        status: t.status,
        current: _currentLang === t.language_code,
        progress: t.progress_percent,
        error: t.error || null,
      }),
    );
  }

  // Free-form input: type a language code (ru, ja, en…) and press Enter
  // to enqueue a translation. The daemon dedups in-flight requests, so
  // mashing Enter doesn't spawn multiple workers.
  const input = document.createElement("input");
  input.type = "text";
  input.maxLength = 16;
  input.className = "lang-input";
  input.placeholder = "+ lang";
  input.title = "Type a language code (ru / ja / de…) and press Enter";
  input.addEventListener("keydown", (ev) => {
    if (ev.key !== "Enter") return;
    ev.preventDefault();
    const val = input.value.trim();
    if (!val) return;
    if (!_job) return;
    input.disabled = true;
    // Capture the job at request time: the panel may switch jobs before
    // the POST resolves, and the response belongs to THIS job only.
    const reqJob = _job;
    daemon.translateTranscript(reqJob.id, val)
      .then((result) => {
        input.value = "";
        // Panel moved to another job (same-id patches replace the object,
        // so compare ids):
        // the SSE translation_updated path will refresh it if we come back.
        if (!_job || _job.id !== reqJob.id) return;
        // If the daemon told us this IS the source language, just switch
        // the view — no chip needs to appear (the source chip already
        // exists). A dedup response of "partial" means a previous run
        // already produced usable (if incomplete) text — same deal.
        if (result.is_source || result.status === "done" || result.status === "partial") {
          _showLanguage(result.language_code).catch(() => {});
          return;
        }
        // Optimistic chip insert: render the queued chip immediately
        // from the POST response so the user sees feedback even if the
        // /events SSE connection is currently broken (e.g. mid-reconnect
        // after a daemon restart). The follow-up translation_updated
        // event refreshes the same entry as soon as the worker emits one.
        if (_job && result.language_code) {
          const code = result.language_code;
          const existing = _job.transcript_translations || [];
          if (!existing.some((t) => t.language_code === code)) {
            _job.transcript_translations = [
              ...existing,
              {
                language_code: code,
                status: result.status,
                progress_percent: result.progress_percent ?? 0,
                error: null,
              },
            ];
            _renderChips();
            _renderSourceNotice();
            _renderMissingBadge();
            _renderDiagnosticsControl();
          }
        }
      })
      .catch((err) => {
        // Show the error inline next to the input so the user knows it
        // didn't take.
        const note = document.createElement("span");
        note.className = "lang-error";
        note.textContent = stringifyError(err);
        input.parentElement?.appendChild(note);
        setTimeout(() => note.remove(), 4000);
      })
      .finally(() => {
        input.disabled = false;
      });
  });
  langBarEl.appendChild(input);

  // Retry-all button (appears when ≥1 chip is ``failed`` OR ``partial`` —
  // the daemon's retry-all endpoint re-queues both).
  const hasRetryable = cached.some(
    (t) => t.status === "failed" || t.status === "partial",
  );
  if (hasRetryable) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "lang-chip lang-chip--retry";
    btn.textContent = "Retry failed";
    btn.title =
      "Re-queue every failed or partially-translated language for this job.";
    btn.addEventListener("click", () => {
      btn.disabled = true;
      daemon.retryAllTranslations(_job.id)
        .catch((err) => {
          // Surface failures so the user knows the click did something
          // (or didn't) — earlier silent failures looked like a dead button.
          const note = document.createElement("span");
          note.className = "lang-error";
          note.textContent = stringifyError(err);
          btn.parentElement?.appendChild(note);
          setTimeout(() => note.remove(), 4000);
        })
        .finally(() => {
          btn.disabled = false;
        });
    });
    langBarEl.appendChild(btn);
  }
}

/**
 * @param {{
 *   code: string | null,
 *   label: string,
 *   status: "queued"|"running"|"done"|"partial"|"failed",
 *   current: boolean,
 *   progress?: number,
 *   error?: string | null,
 * }} opts
 */
function _makeChip(opts) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "lang-chip";
  if (opts.current) btn.classList.add("lang-chip--current");
  if (opts.status === "running" || opts.status === "queued") {
    btn.classList.add("lang-chip--running");
  }
  if (opts.status === "failed") btn.classList.add("lang-chip--failed");
  // "partial" is selectable like "done" (it has real text) but flagged
  // visually — some lines fell back to the source language.
  if (opts.status === "partial") btn.classList.add("lang-chip--partial");

  if (opts.status === "running" && opts.progress != null) {
    btn.append(opts.label, ` ${opts.progress}%`);
    const dot = document.createElement("span");
    dot.className = "spinner-dot";
    btn.appendChild(dot);
  } else {
    btn.textContent = opts.label;
  }
  if ((opts.status === "failed" || opts.status === "partial") && opts.error) {
    btn.title = opts.error;
  }

  btn.addEventListener("click", () => {
    // For "done" / "partial" / null (source) chips: switch to that
    // language. For in-flight or failed: no-op for now; Phase 3 wires
    // retry.
    if (opts.status !== "done" && opts.status !== "partial") return;
    if ((_currentLang ?? null) === (opts.code ?? null)) {
      // Re-clicking current chip re-injects captions (idempotent, handy
      // if the user reloaded the source tab).
      const key = `${_job?.id}::${opts.code ?? ""}`;
      const cached = _textCache.get(key);
      if (cached) _injectCaptionsIntoTab(cached).catch(() => {});
      return;
    }
    _showLanguage(opts.code).catch((err) =>
      console.warn("[TLDR] language switch failed:", err),
    );
  });
  return btn;
}

// ---------------------------------------------------------------------------
// currentTime polling + highlight
// ---------------------------------------------------------------------------

const POLL_INTERVAL_MS = 500;

async function _startPoll() {
  if (_pollId !== null) return;
  if (!_job || _pollStarting) return;
  const gen = _pollGen;
  const jobId = _job.id;
  _pollStarting = true;
  // Resolve once which tab to poll. ``_findSourceTab`` searches by
  // video_id (YouTube) or by canonical URL (media).
  let tabId;
  try {
    tabId = await _findSourceTab();
  } finally {
    // Only release the flag if no _stopPoll intervened (it resets it).
    if (gen === _pollGen) _pollStarting = false;
  }
  // Stopped or switched job while we were looking — drop this start.
  if (gen !== _pollGen || _job?.id !== jobId || _pollId !== null) return;
  _pollTabId = tabId;
  if (_pollTabId == null) {
    // No matching tab open — nothing to follow. The user can still
    // click [MM:SS] links to open one. Nothing will consume
    // _scrollOnNextHighlight while there's no poll running, so clear it
    // here rather than leaving it to fire much later — whenever a tab
    // finally reappears and a poll starts, the user is reading normally
    // by then, not mid-rebuild, so that later scroll would be unwelcome.
    _scrollOnNextHighlight = false;
    return;
  }
  _pollId = /** @type {number} */ (
    setInterval(() => _pollOnce().catch(() => {}), POLL_INTERVAL_MS)
  );
}

function _stopPoll() {
  _pollGen++;
  _pollStarting = false;
  if (_pollId !== null) {
    clearInterval(_pollId);
    _pollId = null;
  }
  _pollTabId = null;
}

async function _pollOnce() {
  if (_pollTabId == null) return;
  const tabId = _pollTabId;
  const jobId = _job?.id;
  const result = await _readMediaState(tabId);
  if (!result) return;
  if (jobId && _onMediaSample) _onMediaSample({ jobId, tabId, info: result });
  // One-shot override: a rebuild (language switch, translation landing,
  // pending transcript resolving) just collapsed the scroll position —
  // see _scrollOnNextHighlight's doc comment. Consume it immediately so
  // normal paused-reading behavior resumes right after this one forced
  // scroll, regardless of whether _highlight below actually finds
  // anything to scroll to.
  const forceScroll = _scrollOnNextHighlight;
  _scrollOnNextHighlight = false;
  // An active find-in-transcript query owns the scroll position: keep
  // marking the playing line, but never yank the viewport away from the
  // match the user is looking at. Clearing the query resumes auto-scroll.
  if (_searchQuery) {
    _highlight(result.currentTime, /* scroll */ false);
    return;
  }
  if (result.paused && !forceScroll) {
    // Paused → don't autoscroll; just leave the current highlight as it
    // is so the user can read freely.
    _highlight(result.currentTime, /* scroll */ false);
    return;
  }
  _highlight(result.currentTime, /* scroll */ true);
}

/**
 * Probe every frame and return the state of the page's main media element
 * (longest finite duration across frames — the film, not an ad; see
 * lib/media-frames.js). Returns null if no tab / no media found (e.g. user
 * reloaded the source page, killing playback).
 *
 * @param {number} tabId
 * @returns {Promise<import("../lib/media-frames.js").MediaInfo | null>}
 */
async function _readMediaState(tabId) {
  try {
    const best = await probeTab(tabId, expectedMediaRange(), mediaTargetFrames());
    if (!best) return null;
    _maybeRebindCaptions(best.info);
    // Known duration but nothing matches (ad, another video, different
    // rip): stop following rather than track the wrong media.
    if (!best.info.matches && expectedMediaRange()) return null;
    return best.info;
  } catch {
    // Tab gone or extension lost permission — silently stop polling
    // so we don't spam the console.
    _stopPoll();
  }
  return null;
}

// ---------------------------------------------------------------------------
// Search (find in transcript)
// ---------------------------------------------------------------------------
//
// Searches whatever _renderLines last rendered (original or translation).
// The folded text of every line is cached once per render (_searchIndex,
// built lazily on the first query after a render) so a keystroke only
// re-runs indexOf over cached strings. Highlighting rewrites only the
// children of `span.tx-text`; clearing puts the plain text back, so the
// DOM is exactly what _renderLines produced.

const SEARCH_DEBOUNCE_MS = 150;

/** Folded query currently applied ("" = no search). */
let _searchQuery = "";
/** Per-line folded cache for the current render; null = rebuild on next use.
 *  @type {Array<{ span: HTMLElement, text: string, folded: import("../lib/text-search.js").FoldedText }> | null} */
let _searchIndex = null;
/** Spans currently holding <mark>s → their plain text, restored on the
 *  next run / clear. @type {Map<HTMLElement, string>} */
const _markedSpans = new Map();
/** Every <mark> of the current query, in document order. @type {HTMLElement[]} */
let _searchHits = [];
let _searchCurrent = -1;
let _searchDebounceId = /** @type {number | null} */ (null);

/**
 * Whether find-in-transcript applies to the current job (app.js uses this
 * to decide whether Cmd/Ctrl+F is ours or the browser's).
 * @returns {boolean}
 */
export function canSearch() {
  return !!_job && _shouldShowTab();
}

/** Focus the find input and select its text (Cmd/Ctrl+F). */
export function focusSearch() {
  if (!searchInputEl || !canSearch()) return;
  searchInputEl.focus();
  searchInputEl.select();
}

/**
 * Prefill the query (library → side panel hand-over) and select the first
 * match. Before the transcript has rendered this just stores the query —
 * `_onLinesRendered` applies it, and scrolls to the first match, once the
 * lazy load finishes.
 * @param {string} query
 */
export function setSearchQuery(query) {
  if (!searchInputEl || !canSearch()) return;
  searchInputEl.value = query;
  _cancelSearchDebounce();
  _runSearch(query);
}

/** Called at the end of every _renderLines: fresh DOM, stale cache. */
function _onLinesRendered() {
  _searchIndex = null;
  _markedSpans.clear();
  _searchHits = [];
  _searchCurrent = -1;
  if (_searchQuery) _applySearch();
}

function _cancelSearchDebounce() {
  if (_searchDebounceId !== null) {
    clearTimeout(_searchDebounceId);
    _searchDebounceId = null;
  }
}

/** Drop the query and every highlight (Esc, job switch). */
function _clearSearch() {
  _cancelSearchDebounce();
  if (searchInputEl) searchInputEl.value = "";
  _runSearch("");
}

/** @param {string} raw */
function _runSearch(raw) {
  _searchQuery = foldQuery(raw);
  _applySearch();
}

function _buildSearchIndex() {
  if (_searchIndex) return _searchIndex;
  _searchIndex = [];
  if (!bodyEl) return _searchIndex;
  for (const el of bodyEl.querySelectorAll("p.tx-line > span.tx-text")) {
    const span = /** @type {HTMLElement} */ (el);
    const text = span.textContent || "";
    _searchIndex.push({ span, text, folded: foldWithMap(text) });
  }
  return _searchIndex;
}

/** Re-highlight every hit of `_searchQuery` and select the first one. */
function _applySearch() {
  for (const [span, text] of _markedSpans) span.textContent = text;
  _markedSpans.clear();
  _searchHits = [];
  _searchCurrent = -1;
  if (_searchQuery) {
    for (const entry of _buildSearchIndex()) {
      const ranges = findMatches(entry.folded, _searchQuery);
      if (ranges.length === 0) continue;
      const frag = document.createDocumentFragment();
      let pos = 0;
      for (const [start, end] of ranges) {
        if (start > pos) frag.appendChild(document.createTextNode(entry.text.slice(pos, start)));
        const mark = document.createElement("mark");
        mark.className = "tx-hit";
        mark.textContent = entry.text.slice(start, end);
        frag.appendChild(mark);
        _searchHits.push(mark);
        pos = end;
      }
      if (pos < entry.text.length) frag.appendChild(document.createTextNode(entry.text.slice(pos)));
      entry.span.replaceChildren(frag);
      _markedSpans.set(entry.span, entry.text);
    }
  }
  if (_searchHits.length > 0) _selectHit(0);
  _renderSearchCount();
}

/** @param {number} idx */
function _selectHit(idx) {
  if (_searchHits.length === 0) return;
  const n = _searchHits.length;
  const next = ((idx % n) + n) % n;
  _searchHits[_searchCurrent]?.classList.remove("tx-hit--current");
  _searchCurrent = next;
  const mark = _searchHits[next];
  mark.classList.add("tx-hit--current");
  mark.scrollIntoView({ block: "center" });
  _renderSearchCount();
}

function _renderSearchCount() {
  const n = _searchHits.length;
  if (searchCountEl) {
    searchCountEl.textContent = !_searchQuery
      ? ""
      : n === 0
        ? "No matches"
        : `${_searchCurrent + 1} / ${n}`;
  }
  if (searchPrevBtn) searchPrevBtn.disabled = n === 0;
  if (searchNextBtn) searchNextBtn.disabled = n === 0;
}

searchInputEl?.addEventListener("input", () => {
  _cancelSearchDebounce();
  const raw = searchInputEl.value;
  // Emptying the box (incl. the native ✕ of type=search) clears at once.
  if (!raw.trim()) {
    _runSearch("");
    return;
  }
  _searchDebounceId = window.setTimeout(() => {
    _searchDebounceId = null;
    _runSearch(raw);
  }, SEARCH_DEBOUNCE_MS);
});

searchInputEl?.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") {
    ev.preventDefault();
    // Enter right after typing: apply the pending query now instead of
    // stepping through stale hits.
    if (_searchDebounceId !== null || foldQuery(searchInputEl.value) !== _searchQuery) {
      _cancelSearchDebounce();
      _runSearch(searchInputEl.value);
      if (ev.shiftKey && _searchHits.length > 0) _selectHit(-1);
      return;
    }
    _selectHit(_searchCurrent + (ev.shiftKey ? -1 : 1));
  } else if (ev.key === "Escape") {
    ev.preventDefault();
    _clearSearch();
  }
});

searchPrevBtn?.addEventListener("click", () => _selectHit(_searchCurrent - 1));
searchNextBtn?.addEventListener("click", () => _selectHit(_searchCurrent + 1));

/**
 * Binary search ``_cues`` for the line that covers ``currentSec`` and
 * apply ``.tx-line--current`` (clearing any previous). If ``scroll`` is
 * true and the line is out of viewport, scroll it into view smoothly.
 *
 * @param {number} currentSec
 * @param {boolean} scroll
 */
function _highlight(currentSec, scroll) {
  if (!_cues.length) return;
  // Fast path: still inside the cached cue's range.
  if (
    _lastCueIdx >= 0 &&
    _lastCueIdx < _cues.length &&
    currentSec >= _cues[_lastCueIdx].sec &&
    (_lastCueIdx === _cues.length - 1 || currentSec < _cues[_lastCueIdx + 1].sec)
  ) {
    return;
  }
  // Binary search for the largest cue.sec <= currentSec.
  let lo = 0;
  let hi = _cues.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (_cues[mid].sec <= currentSec) lo = mid;
    else hi = mid - 1;
  }
  if (lo === _lastCueIdx) return;
  if (_lastCueIdx >= 0 && _lastCueIdx < _cues.length) {
    _cues[_lastCueIdx].el.classList.remove("tx-line--current");
  }
  _cues[lo].el.classList.add("tx-line--current");
  _lastCueIdx = lo;
  if (scroll) {
    _onAutoScroll?.();
    _cues[lo].el.scrollIntoView({ block: "center", behavior: "smooth" });
  }
}

/**
 * Locate the tab playing the source media. For YouTube, match by video
 * id (so timestamp / autoplay params don't break the match). For media
 * jobs, match by canonical page URL (fragment stripped on both sides).
 *
 * @returns {Promise<number | null>}
 */
async function _findSourceTab() {
  if (!_job) return null;
  if (_mediaTarget) return _mediaTarget.tabId;
  try {
    const videoId = resolveVideoId(_job);
    if (videoId) {
      const tabs = await chrome.tabs.query({ url: "*://www.youtube.com/watch*" });
      const hit = tabs.find((t) => {
        try {
          return new URL(t.url ?? "").searchParams.get("v") === videoId;
        } catch {
          return false;
        }
      });
      return hit?.id ?? null;
    }
    const targetUrl = _job.url;
    if (!targetUrl) return null;
    const canonical = _stripFragment(targetUrl);
    const tabs = await chrome.tabs.query({});
    const hit = tabs.find((t) => t.url && _stripFragment(t.url) === canonical);
    return hit?.id ?? null;
  } catch {
    return null;
  }
}

function _stripFragment(url) {
  try {
    const u = new URL(url);
    u.hash = "";
    return u.toString();
  } catch {
    return url;
  }
}

// ---------------------------------------------------------------------------
// WebVTT injection
// ---------------------------------------------------------------------------

/** Transcript currently shown as captions in the source tab (null = none). @type {TranscriptResponse | null} */
let _captionsData = null;
let _lastRebindAt = 0;
/** Frame URL of the last successful bind; auto-rebind stays in it. @type {string | null} */
let _boundFrameUrl = null;
const REBIND_MIN_INTERVAL_MS = 3000;

/**
 * Render ``data.text`` as a caption overlay over the source tab's main
 * <video>, in whichever frame it lives (cross-origin iframes included).
 * Self-rendered rather than a native <track> because custom players often
 * hide native text-track rendering. Audio-only pages are skipped — the
 * side-panel transcript is the captions surface there.
 *
 * Explicit calls (language pick, render) bind to whatever is eligible and
 * reset the remembered frame; ``auto`` (poll rebind) is confined to it.
 *
 * @param {TranscriptResponse} data
 * @param {boolean} [auto]
 */
async function _injectCaptionsIntoTab(data, auto = false) {
  if (!_job) return;
  const tabId = await _findSourceTab();
  if (tabId == null) return;
  const cues = cuesFromText(data.text);
  if (!cues.length) return;
  _captionsData = data;
  if (!auto) _boundFrameUrl = null;
  try {
    const bound = await installCaptionsInTab(
      tabId,
      cues,
      data.language_code || "x-tldr",
      expectedRange(_expectedDuration(), cues[cues.length - 1].start),
      auto ? _boundFrameUrl : null,
      mediaTargetFrames(),
    );
    if (bound) _boundFrameUrl = bound;
  } catch {
    // Tab gone / restricted page (chrome://, Web Store). Silent.
  }
}

/**
 * Expected duration window of the current job's media (see
 * lib/media-frames.js expectedRange): the job's duration, else the last
 * rendered transcript marker as a lower bound. null = unknown. app.js uses
 * it so a timecode click during a pre-roll ad seeks the film.
 *
 * @returns {import("../lib/media-frames.js").DurationRange | null}
 */
export function expectedMediaRange() {
  if (!_job) return null;
  return expectedRange(
    _expectedDuration(),
    _cues.length ? _cues[_cues.length - 1].sec : 0,
  );
}

/**
 * Called from the poll with the main media's state: if captions are wanted
 * but the overlay isn't bound to that element (player swapped its <video>
 * after an ad, page reloaded), re-inject if canAutoRebind allows. Throttled so a page where
 * installation can't succeed doesn't get hammered every 500 ms.
 *
 * @param {import("../lib/media-frames.js").MediaInfo} info
 */
function _maybeRebindCaptions(info) {
  // Never for unknown duration, a non-matching element (ad, other video,
  // other rip) or a different player frame — see canAutoRebind.
  if (!_captionsData) return;
  if (!canAutoRebind(info, expectedMediaRange(), _boundFrameUrl)) return;
  const key = `${_job?.id}::${_currentLang ?? ""}`;
  if (_textCache.get(key) !== _captionsData) return;
  const now = Date.now();
  if (now - _lastRebindAt < REBIND_MIN_INTERVAL_MS) return;
  _lastRebindAt = now;
  _injectCaptionsIntoTab(_captionsData, true).catch(() => {});
}
