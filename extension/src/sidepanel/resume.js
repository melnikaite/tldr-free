// "Land where the reader left it": per-job view state (active tab, a scroll
// anchor per tab, playback position) saved to the daemon
// (PATCH /jobs/{id}/view-state, returned inline as JobDetails.view_state)
// and restored automatically — no buttons. Pure decisions live in
// lib/view-state.js; this module is the DOM / chrome.* glue, driven by
// app.js:
//
//   attach(job)            a job is shown (setActiveJob) → its saved tab
//   detach()               the view switches away (_scrollTopForSwitch)
//   restoreActiveTab(job)  after the job's content rendered (loadAndRender)
//   noteTab(tab, byUser)   Summary/Transcript switch
//   cancelRestore()        something else owns the scroll (search hand-over)
//   onMediaSample(sample)  playback position from a media probe
//
// Never fights the reader: any wheel / touch / key / mouse input, a tab
// click, or the transcript's own follow-the-playing-line scroll cancels a
// restore in progress; jobs that are still streaming are never restored.
// Writes are debounced, flushed for the old job before a switch and with
// keepalive when the panel hides. Two panels in two windows each write
// their own state (last write wins); nothing live-syncs between them.

import { daemon } from "../lib/daemon-client.js";
import { seekTab } from "../lib/media-frames.js";
import { programmaticScrollTo, setFollowing } from "../lib/scroll-follow.js";
import {
  computeAnchor,
  hasExplicitTime,
  initialPlayback,
  resolveAnchor,
  resumeDecision,
  stepPlayback,
} from "../lib/view-state.js";
import * as transcript from "./transcript.js";

/** @typedef {import("../lib/api-types.js").JobDetails} JobDetails */
/** @typedef {import("../lib/api-types.js").JobViewStateUpdate} JobViewStateUpdate */
/** @typedef {import("../lib/view-state.js").ScrollAnchor} ScrollAnchor */
/** @typedef {"summary" | "transcript"} Tab */

const SCROLL_SAVE_DEBOUNCE_MS = 1000;
/** Re-check cadence while waiting for content / re-applying. */
const RESTORE_TICK_MS = 100;
/** Give up waiting for the anchor's element; use the ratio fallback. */
const RESTORE_WAIT_MS = 10000;
/** After the first apply, keep re-applying through late layout shifts. */
const RESTORE_SETTLE_MS = 2500;
/** Scroll events this soon after attach / restore end are ours, not the reader's. */
const SUPPRESS_AFTER_MS = 400;
const MEMO_MAX = 50;

/** Shown job id (null = detached: nothing is recorded). @type {string | null} */
let _jobId = null;
/**
 * What THIS panel wrote per job — merged over the daemon's copy on attach,
 * so a quick A → B → A doesn't read A's state before the flush for A
 * landed. Only our own writes: never shadows a newer write from another
 * window's panel with something we merely read. @type {Map<string, JobViewStateUpdate>}
 */
const _memo = new Map();
/** The attached job's effective view state (daemon copy + our writes). @type {JobViewStateUpdate} */
let _state = {};
/** Unsent changes. @type {{ jobId: string, patch: JobViewStateUpdate } | null} */
let _pending = null;
let _flushTimer = /** @type {ReturnType<typeof setTimeout> | null} */ (null);
let _suppressUntil = 0;
/** @type {import("../lib/view-state.js").PlaybackState} */
let _playback = initialPlayback(null);
/** "<jobId>|<frameUrl>|<mediaId>" of media the resume decision was made for. */
const _resumeDecided = new Set();
/** Job whose next restore a Library search hand-over replaces. */
let _handoffJobId = /** @type {string | null} */ (null);

/**
 * @type {{ tab: Tab, anchor: ScrollAnchor, startedAt: number,
 *          appliedAt: number, timer: ReturnType<typeof setInterval> } | null}
 */
let _restore = null;

// ---------------------------------------------------------------------------
// DOM measurements
// ---------------------------------------------------------------------------

function _root() {
  return document.scrollingElement || document.documentElement;
}

function _scrollMax() {
  const r = _root();
  return Math.max(0, r.scrollHeight - window.innerHeight);
}

/** @returns {Tab} */
function _activeTab() {
  return document.getElementById("pane-transcript")?.classList.contains("tab-pane--active")
    ? "transcript"
    : "summary";
}

const _SUMMARY_BLOCKS = "p, li, h1, h2, h3, h4, h5, h6, pre, blockquote, table, hr";

/**
 * Anchor items of ``tab`` in document order. Summary: title area, then
 * the summary's text blocks (inserted frame rows excluded, so their late
 * arrival doesn't shift the indices), then chat bubbles. Transcript: the
 * timestamped lines, keyed by their start second.
 *
 * @param {Tab} tab
 * @returns {import("../lib/view-state.js").AnchorItem[]}
 */
function _items(tab) {
  const scrollTop = _root().scrollTop;
  /** @param {Element} el @param {string} key */
  const item = (el, key) => {
    const r = el.getBoundingClientRect();
    return { key, top: r.top + scrollTop, height: r.height };
  };
  if (tab === "transcript") {
    const els = document.querySelectorAll("#transcript-body p.tx-line[data-tx-seconds]");
    return Array.from(els, (el) => item(el, /** @type {HTMLElement} */ (el).dataset.txSeconds || ""));
  }
  const out = [];
  const summary = document.getElementById("summary");
  if (summary) {
    let h = 0;
    for (const el of summary.children) {
      if (el.classList.contains("markdown-body")) continue;
      out.push(item(el, `h${h++}`));
    }
    const body = summary.querySelector(".markdown-body");
    if (body) {
      let s = 0;
      for (const el of body.querySelectorAll(_SUMMARY_BLOCKS)) {
        if (el.closest(".look-frame-row, .chat-frame-row")) continue;
        out.push(item(el, `s${s++}`));
      }
    }
  }
  const chat = document.getElementById("chat-messages");
  if (chat) {
    let c = 0;
    for (const el of chat.children) out.push(item(el, `c${c++}`));
  }
  // Tops must be non-decreasing for computeAnchor's binary search; nested
  // blocks (li > p) already are, hidden ones (top 0, height 0) are dropped.
  return out.filter((i) => i.height > 0);
}

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

/** @param {string} jobId @param {JobViewStateUpdate} patch */
function _remember(jobId, patch) {
  const prev = _memo.get(jobId) || {};
  _memo.delete(jobId);
  _memo.set(jobId, { ...prev, ...patch });
  while (_memo.size > MEMO_MAX) {
    const oldest = _memo.keys().next().value;
    if (oldest === undefined) break;
    _memo.delete(oldest);
  }
}

/** @param {JobViewStateUpdate} patch @param {number} [delay] */
function _queue(patch, delay = SCROLL_SAVE_DEBOUNCE_MS) {
  if (!_jobId) return;
  _remember(_jobId, patch);
  _state = { ..._state, ...patch };
  if (_pending && _pending.jobId !== _jobId) flush();
  _pending = { jobId: _jobId, patch: { ...(_pending?.patch || {}), ...patch } };
  if (delay <= 0) {
    flush();
    return;
  }
  if (_flushTimer === null) _flushTimer = setTimeout(() => flush(), delay);
}

/**
 * Send unsent changes now. Daemon down = silently dropped (best effort).
 * @param {{ keepalive?: boolean }} [opts]
 */
export function flush(opts = {}) {
  if (_flushTimer !== null) {
    clearTimeout(_flushTimer);
    _flushTimer = null;
  }
  if (!_pending) return;
  const { jobId, patch } = _pending;
  _pending = null;
  try {
    daemon.patchViewState(jobId, patch, { keepalive: !!opts.keepalive }).catch(() => {});
  } catch {
    // never let a best-effort save break the panel
  }
}

// ---------------------------------------------------------------------------
// Job lifecycle
// ---------------------------------------------------------------------------

/**
 * A job is shown. Returns the tab to show it on (saved one), or null when
 * nothing was saved. No-op (null) when the job is already attached.
 *
 * @param {JobDetails | null} job
 * @returns {Tab | null}
 */
export function attach(job) {
  const id = job?.id ?? null;
  if (id === _jobId) return null;
  detach();
  // A hand-over is applied right after attach (app.js setActiveJob), so any
  // older one is stale here.
  _handoffJobId = null;
  if (!job || !id) return null;
  _jobId = id;
  const saved = job.view_state || {};
  const memo = _memo.get(id) || {};
  const merged = { ...saved, ...memo };
  _state = {
    active_tab: merged.active_tab ?? null,
    summary_scroll: merged.summary_scroll ?? null,
    transcript_scroll: merged.transcript_scroll ?? null,
    playback_seconds: merged.playback_seconds ?? null,
  };
  _playback = initialPlayback(merged.playback_seconds);
  _suppressUntil = performance.now() + SUPPRESS_AFTER_MS;
  const tab = merged.active_tab;
  if (tab === "transcript" && job.kind !== "youtube" && job.kind !== "media") return "summary";
  return tab === "summary" || tab === "transcript" ? tab : null;
}

/** The view switches away from the shown job: save what's pending, stop recording. */
export function detach() {
  cancelRestore();
  flush();
  _jobId = null;
  _state = {};
}

/**
 * Restore the saved scroll position of the active tab once its content is
 * there. Skipped for jobs not done (a stream decides its own position) and
 * when a Library search hand-over took this job.
 *
 * @param {JobDetails} job
 */
export function restoreActiveTab(job) {
  if (_handoffJobId === job.id) {
    _handoffJobId = null;  // one-shot: the hand-over owns this showing only
    return;
  }
  if (job.id !== _jobId || job.status !== "done") return;
  _startRestore(_activeTab());
}

/** @param {Tab} tab */
function _startRestore(tab) {
  cancelRestore();
  if (!_jobId) return;
  const anchor = tab === "transcript" ? _state.transcript_scroll : _state.summary_scroll;
  if (!anchor) return;
  if (tab === "transcript") transcript.holdForcedScroll(true);
  const now = performance.now();
  _restore = {
    tab,
    anchor,
    startedAt: now,
    appliedAt: 0,
    timer: setInterval(_restoreTick, RESTORE_TICK_MS),
  };
  _restoreTick();
}

function _restoreTick() {
  const r = _restore;
  if (!r) return;
  const now = performance.now();
  if (!_jobId || _activeTab() !== r.tab) {
    // Wait briefly for a programmatic tab switch to land; otherwise give up.
    if (now - r.startedAt > RESTORE_WAIT_MS) cancelRestore();
    return;
  }
  const items = _items(r.tab);
  const waitedOut = now - r.startedAt > RESTORE_WAIT_MS;
  // Nothing rendered yet (transcript lazy-loading) → keep waiting.
  if (!items.length && !waitedOut) return;
  const top = resolveAnchor(items, r.anchor, _scrollMax(), {
    numericKeys: r.tab === "transcript",
    allowRatio: waitedOut,
  });
  if (top === null) {
    if (waitedOut) cancelRestore();
    return;
  }
  if (Math.abs(_root().scrollTop - top) >= 1) {
    setFollowing(r.anchor.key === "end");
    programmaticScrollTo(top);
  }
  if (!r.appliedAt) r.appliedAt = now;
  if (now - r.appliedAt > RESTORE_SETTLE_MS) cancelRestore();
}

/** Stop a restore in progress (reader input, search hand-over, switch). */
export function cancelRestore() {
  if (!_restore) return;
  clearInterval(_restore.timer);
  if (_restore.tab === "transcript") transcript.holdForcedScroll(false);
  _restore = null;
  _suppressUntil = performance.now() + SUPPRESS_AFTER_MS;
}

/**
 * A Library search hand-over took ``jobId``: it owns the scroll position.
 * @param {string} jobId
 */
export function noteSearchHandoff(jobId) {
  _handoffJobId = jobId;
  cancelRestore();
}

/**
 * Summary/Transcript switch. A reader's click is remembered and brings
 * back that tab's last position (both panes share the page scroll).
 *
 * @param {Tab} tab
 * @param {boolean} byUser
 */
export function noteTab(tab, byUser) {
  if (!byUser) return;
  cancelRestore();
  if (!_jobId) return;
  _queue({ active_tab: tab });
  _startRestore(tab);
}

// ---------------------------------------------------------------------------
// Scroll recording
// ---------------------------------------------------------------------------

let _scrollRaf = 0;

function _recordScroll() {
  _scrollRaf = 0;
  if (!_jobId || _restore || performance.now() < _suppressUntil) return;
  if (document.visibilityState !== "visible") return;
  const tab = _activeTab();
  const items = _items(tab);
  if (!items.length) return;
  const anchor = computeAnchor(items, _root().scrollTop, _scrollMax());
  _queue(tab === "transcript" ? { transcript_scroll: anchor } : { summary_scroll: anchor });
}

window.addEventListener("scroll", () => {
  if (!_scrollRaf) _scrollRaf = requestAnimationFrame(_recordScroll);
}, { passive: true });

// Any reader input wins over a restore in progress.
for (const type of ["wheel", "touchstart", "mousedown", "keydown"]) {
  window.addEventListener(type, () => cancelRestore(), { passive: true, capture: true });
}

// The transcript following the playing line owns the scroll while playing.
transcript.setAutoScrollListener(() => cancelRestore());

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState !== "visible") {
    cancelRestore();
    flush({ keepalive: true });
  }
});
window.addEventListener("pagehide", () => flush({ keepalive: true }));

// ---------------------------------------------------------------------------
// Playback position
// ---------------------------------------------------------------------------

/**
 * One probe of the shown job's media (transcript poll, or app.js's chip
 * poll while the Summary tab is shown). Records the position and, once per
 * media element, resumes freshly loaded media to the saved position.
 *
 * @param {{ jobId: string, tabId: number, info: import("../lib/media-frames.js").MediaInfo } | null} sample
 */
export async function onMediaSample(sample) {
  if (!sample || sample.jobId !== _jobId) return;
  const { jobId, tabId, info } = sample;
  const key = `${jobId}|${info.frameUrl}|${info.mediaId ?? ""}`;
  if (info.mediaId && !_resumeDecided.has(key)) {
    let pageUrl = "";
    try {
      pageUrl = (await chrome.tabs.get(tabId)).url || "";
    } catch {
      return;
    }
    if (sample.jobId !== _jobId || _resumeDecided.has(key)) return;
    const urlHasTime = hasExplicitTime(pageUrl) || hasExplicitTime(info.frameUrl);
    const d = resumeDecision(info, _playback.saved, urlHasTime);
    if (d.decided) {
      _resumeDecided.add(key);
      if (_resumeDecided.size > 200) _resumeDecided.clear();
    }
    if (d.seek !== null) {
      seekTab(tabId, d.seek, transcript.expectedMediaRange(), transcript.mediaTargetFrames())
        .catch(() => {});
      return;  // the next sample reports the resumed position
    }
  }
  const step = stepPlayback(_playback, info, Date.now());
  _playback = step.state;
  if (step.write !== undefined) _queue({ playback_seconds: step.write }, 0);
}

transcript.setMediaSampleListener((s) => {
  onMediaSample(s).catch(() => {});
});
