// Side panel controller — action mode.
//
// Lifecycle:
//   - On open: read activeJob:<windowId> from session storage, fetch job details.
//     If status=done → render cached summary_md. Otherwise subscribe to
//     /events filtered by job_id and pipe stage / delta / done into the
//     summary area in real time.
//   - On `job-created` broadcast (from background.js after a toolbar click,
//     or from Library on retry/open): if shouldSwitch=true, switch to the
//     new job. This is the primary path; storage.onChanged is a backup
//     (same-value sets aren't guaranteed to notify).
//   - On `set-active-tab` broadcast (background.js noticed the active tab
//     changed): switch the panel to that tab's cached job, or render
//     "no summary yet" if it has none. The message arrives twice per
//     switch — once before listJobs (jobId omitted) so the panel can
//     blank to a spinner, and once after (jobId resolved) so it can
//     render the final state. A monotonic `version` discards stale
//     phase-2 messages when the user switches again before listJobs
//     for the previous tab finishes.
//   - Chat history persists in SQLite (per job). On job switch we GET
//     /jobs/{id}/messages and render the saved bubbles before any new
//     question.
//   - Processing-badge counter is driven by GET /events (no polling) — we
//     keep a local count of jobs in queued/running status and recompute on
//     every relevant event. One initial GET seeds the count.
//
// State (per window — each Chrome window has its own panel document):
//   chrome.storage.session["activeJob:<windowId>"] → {jobId, url} the panel
//   of that window follows (lib/active-job.js). The panel learns its window
//   via chrome.windows.getCurrent() and ignores broadcasts / storage changes
//   carrying another windowId.

import { daemon } from "../lib/daemon-client.js";
import { getCookiesForDomain, getCookiesForUrl } from "../lib/cookies.js";
import { classifyError, describeQueuedDetail, isDaemonUnreachable } from "../lib/error-hints.js";
import { openEventStream } from "../lib/event-stream.js";
import {
  buildFrameRow,
  MOMENT_MATCH_TOLERANCE_SECONDS,
} from "../lib/frame-thumbnails.js";
import { renderMarkdown } from "../lib/markdown.js";
import { probeTab, seekTab } from "../lib/media-frames.js";
import {
  EMBED_PATTERNS,
  buildChips,
  chipKeyForJob,
  formatDuration,
  scanFrame,
} from "../lib/page-videos.js";
import { normalizeUrl, pickTabForUrl, sameMediaPage } from "../lib/url.js";
import { PAGE_JOB_KINDS, activeJobKey, searchHandoffKey } from "../lib/active-job.js";
import { followScrollToEnd, noteBeforeContentUpdate, programmaticScrollTo, setFollowing } from "../lib/scroll-follow.js";
import { isPointerHeld, onPointerRelease, patchChildren } from "../lib/live-render.js";
import { escapeHtml, stringifyError } from "../lib/utils.js";
import { formatStagePercent, isPercentOnlyUpdate } from "../lib/stage-progress.js";
import {
  setActiveJob as _chatSetActiveJob,
  peekActiveJob,
  renderHistory,
  clearChat,
  noteJobRetried,
  noteJobStatus,
} from "./chat.js";
import * as transcript from "./transcript.js";
import * as resume from "./resume.js";
import { buildWelcomeView } from "./welcome.js";

/**
 * This panel's window. Every per-window key / broadcast is matched against
 * it; resolved once (a panel document never moves between windows).
 */
const _windowIdReady = chrome.windows.getCurrent().then((w) => w.id ?? null);

/** True when a message / state is addressed to this panel's window. @param {unknown} windowId */
async function _isMyWindow(windowId) {
  return typeof windowId === "number" && windowId === (await _windowIdReady);
}

/** Scroll to the top on a genuine view switch; stop following the end. */
function _scrollTopForSwitch() {
  // Save + stop recording the job we leave BEFORE scrolling, so the jump to
  // the top is never recorded as the reader's position (resume.js).
  resume.detach();
  setFollowing(false);
  programmaticScrollTo(0);
}

/** Remember the id we last broadcast so we only reset the tab on real switches. */
let _lastBroadcastJobId = /** @type {string | null} */ (null);

/**
 * Set the active job everywhere that cares about it: chat (Q&A bubbles,
 * history rendering) and the transcript tab controller (lazy fetch +
 * polling lifecycle). Always go through this wrapper rather than calling
 * the chat-only setter directly — the transcript tab needs to know when
 * the job changes to reset its cache and stop the currentTime poll.
 *
 * When the user actually switches Chrome tabs to a different summarised
 * job (id A → id B), the visual tab is reset to Summary so they see
 * the canonical view of the new content. We deliberately do NOT reset
 * when going from "no job" → "job" (the user just clicked Process from
 * the Transcript tab; keep them there to watch the transcript stream
 * in) or for in-place patches (same id, e.g. yt-dlp title fill).
 *
 * @param {import("../lib/api-types.js").JobDetails | null} job
 */
function setActiveJob(job) {
  _chatSetActiveJob(job);
  _syncChipsToJob(job);
  transcript.setJob(job);
  // The tab the reader left this job on (null = never saved / same job).
  const savedTab = resume.attach(job);
  const newId = job?.id ?? null;
  const wasNoJob = _lastBroadcastJobId == null;
  if (newId !== _lastBroadcastJobId) {
    _lastBroadcastJobId = newId;
    // A different job is shown — a hand-over for some other job is moot.
    if (newId && _pendingSearchHandoff && _pendingSearchHandoff.jobId !== newId) {
      _pendingSearchHandoff = null;
    }
    // Only force a summary-tab view when the user actually switched
    // between two existing jobs. Going from no-job → job is the
    // "just kicked off processing" path — leave the tab choice alone.
    // A saved tab (resume.js) wins: the reader lands where they left off.
    if (typeof switchTab === "function") {
      if (savedTab) switchTab(savedTab);
      else if (!wasNoJob) switchTab("summary");
    }
  }
  // Library hand-over waiting for exactly this job — apply it now, AFTER
  // the summary-tab reset above (and after transcript.setJob cleared any
  // previous query), so it isn't immediately undone.
  if (newId && _pendingSearchHandoff?.jobId === newId) {
    const handoff = _pendingSearchHandoff;
    _pendingSearchHandoff = null;
    if (Date.now() - handoff.at < SEARCH_HANDOFF_TTL_MS) _applySearchHandoff(handoff);
  }
}

// Sidepanel needs every event type — stage/delta drive the active job's
// timeline + summary stream, job/workers drive the badge.
const eventStream = openEventStream();

// Module-level replay buffer: jobId → accumulated markdown text.
// Keeps growing as delta events arrive; lets the panel immediately show
// everything buffered so far when the user re-opens mid-generation, instead
// of starting from the current moment. Cleared on job completion or deletion.
/** @type {Map<string, string>} */
const streamAccCache = new Map();

const summaryEl = /** @type {HTMLElement} */ (document.getElementById("summary"));
const badgeEl = /** @type {HTMLElement} */ (document.getElementById("processing-badge"));
const badgeCountEl = /** @type {HTMLElement} */ (document.getElementById("processing-count"));
const stageBadgeEl = /** @type {HTMLElement} */ (document.getElementById("stage-badge"));
const openLibraryBtn = /** @type {HTMLButtonElement} */ (document.getElementById("open-library"));
const chatInput = /** @type {HTMLTextAreaElement} */ (document.getElementById("chat-input"));
const chatSubmit = /** @type {HTMLButtonElement | null} */ (
  document.querySelector("#chat-form button[type='submit']")
);

/** Unsubscribe function for the currently-watched job's event subscription,
 *  or null when no job is being followed. */
let activeStreamUnsubscribe = /** @type {(() => void) | null} */ (null);
/** Set of job ids currently in queued/running — drives the badge counter. */
const activeJobIds = new Set();

openLibraryBtn?.addEventListener("click", () => {
  chrome.tabs.create({ url: chrome.runtime.getURL("src/library/index.html") });
});

// ---------------------------------------------------------------------------
// Video chips (see lib/page-videos.js and "Video chips" in .claude/extension.md)
//
// A chip bar under the topbar: "Page" (the page job, what the toolbar
// makes) plus one chip per video live in the current tab. Each chip is its
// own job, found by its key (= job URL). Chips are rebuilt from the tab on
// open / tab switch / sniff:<tabId> change / a 3 s poll while visible —
// never restored from the DB. The bar is hidden while a tab has no videos.
//
// Selection follows the shown job (`_syncChipsToJob`, called from
// setActiveJob): whichever chip's key equals job.url is highlighted, so a
// job created from a chip (background flips activeJob:<windowId>) lands on it. A
// video chip's tab/frame/duration become transcript.js's media target, so
// seek + captions hit that element.
// ---------------------------------------------------------------------------

const chipBarEl = /** @type {HTMLElement | null} */ (document.getElementById("chip-bar"));
const CHIP_POLL_MS = 3000;
/** Tab the chips describe. @type {number | null} */
let _chipTabId = null;
/** normalizeUrl(tab.url) — the Page chip's key. */
let _chipPageUrl = "";
/**
 * Page URL the current media target (transcript.setMediaTarget) was built
 * for — re-checked against the tab before seeking it (tab may have navigated).
 */
let _mediaTargetPageUrl = "";
/** @type {import("../lib/page-videos.js").VideoChip[]} */
let _chips = [];
/** "page", a video chip key, or null (shown job isn't one of this tab's). @type {string | null} */
let _selectedChip = "page";
/** Selected chip per tab, in memory only. @type {Map<number, string>} */
const _selectedByTab = new Map();
/** key → job id (null = no job yet). Filled lazily via listJobs({url}). @type {Map<string, string | null>} */
const _jobIdByKey = new Map();
let _chipPollId = /** @type {number | null} */ (null);
let _chipRefreshSeq = 0;
let _chipRefreshTimer = /** @type {number | null} */ (null);
let _chipBarSig = "";
/**
 * Page URL → job last shown for it (a video chip's job; null = the page
 * itself), mirrored from the daemon (GET/PUT /view-state/page) so reopening
 * the page — even after a browser restart — lands on that video.
 * @type {Map<string, string | null>}
 */
const _pageChoice = new Map();
/** Chip the reader clicked whose job doesn't exist yet (CTA) — remembered once it does. */
let _pendingChoiceKey = /** @type {string | null} */ (null);

/**
 * Persist the reader's chip choice for a page (explicit clicks only —
 * automatic view changes never overwrite it).
 * @param {string} pageUrl
 * @param {string | null} jobId
 */
function _rememberPageChoice(pageUrl, jobId) {
  if (!pageUrl || _pageChoice.get(pageUrl) === jobId) return;
  _pageChoice.set(pageUrl, jobId);
  daemon.putPageViewState(pageUrl, jobId).catch(() => {});
}

/**
 * The job remembered for ``pageUrl`` (null = none / daemon unreachable).
 * @param {string | null | undefined} pageUrl
 * @returns {Promise<string | null>}
 */
async function _rememberedPageJob(pageUrl) {
  if (!pageUrl) return null;
  if (_pageChoice.has(pageUrl)) return _pageChoice.get(pageUrl) ?? null;
  try {
    const r = await daemon.getPageViewState(pageUrl, { signal: AbortSignal.timeout(1500) });
    const id = r?.job_id ?? null;
    if (!_pageChoice.has(pageUrl)) _pageChoice.set(pageUrl, id);
    return _pageChoice.get(pageUrl) ?? null;
  } catch {
    return null;
  }
}

const _YT_WATCH_RE = /^https?:\/\/(?:[^/]*\.)?(?:youtube\.com|youtu\.be)\//i;
const _PDF_RE = /\.pdf(?:$|[?#])/i;

function _startChipPoll() {
  if (_chipPollId !== null) return;
  _chipPollId = /** @type {number} */ (
    setInterval(() => {
      refreshChips().catch(() => {});
      _samplePlayback().catch(() => {});
    }, CHIP_POLL_MS)
  );
}

/**
 * Playback position while the transcript's own 500 ms poll isn't running
 * (Summary tab shown): one probe per chip-poll tick, fed to resume.js.
 */
async function _samplePlayback() {
  if (document.visibilityState !== "visible") return;
  const sample = await transcript.sampleSourceMedia();
  if (sample) await resume.onMediaSample(sample);
}

function _stopChipPoll() {
  if (_chipPollId !== null) clearInterval(_chipPollId);
  _chipPollId = null;
}

function _scheduleChipRefresh() {
  if (_chipRefreshTimer !== null) return;
  _chipRefreshTimer = /** @type {number} */ (
    setTimeout(() => {
      _chipRefreshTimer = null;
      refreshChips().catch(() => {});
    }, 300)
  );
}

/** Active tab of the panel's window. */
async function _panelTab() {
  const win = await chrome.windows.getCurrent();
  const [tab] = await chrome.tabs.query({ active: true, windowId: win.id });
  return tab;
}

/**
 * A different tab (or a navigation) — forget its chips; selection goes back
 * to Page. Called on set-active-tab phase 1.
 * @param {number | null} tabId
 */
function _resetChipsForTab(tabId) {
  if (tabId != null && tabId === _chipTabId) return;
  _pendingChoiceKey = null;
  _chipTabId = tabId;
  _chipPageUrl = "";
  _chips = [];
  _selectedChip = "page";
  transcript.setMediaTarget(null);
  _mediaTargetPageUrl = "";
  _renderChipBar();
  refreshChips().catch(() => {});
}

/**
 * Whether a set-active-tab for (tabId, url) concerns the tab/page whose
 * video chip is on screen right now.
 * @param {number | undefined} tabId
 * @param {string} url
 */
function _isVideoChipShownFor(tabId, url) {
  return tabId != null && tabId === _chipTabId && url === _chipPageUrl
    && !!_selectedChip && _selectedChip !== "page";
}

/** Rescan the current tab and rebuild the chip list. */
async function refreshChips() {
  const seq = ++_chipRefreshSeq;
  const tab = await _panelTab();
  const usable = !!(tab?.id && tab.url && /^https?:/i.test(tab.url)
    && !_YT_WATCH_RE.test(tab.url) && !_PDF_RE.test(tab.url));
  if (!usable || !tab?.id || !tab.url) {
    // No chips here (YouTube watch page = the video itself, PDFs, chrome://).
    if (seq !== _chipRefreshSeq) return;
    _chips = [];
    _renderChipBar();
    return;
  }
  const tabId = tab.id;
  const pageUrl = normalizeUrl(tab.url);
  /** @type {any[]} */
  let frames = [];
  try {
    frames = await chrome.scripting.executeScript({
      target: { tabId, allFrames: true },
      func: scanFrame,
      args: [EMBED_PATTERNS],
    });
  } catch {
    // restricted page / tab closing
  }
  const key = `sniff:${tabId}`;
  const stored = await chrome.storage.session.get(key);
  const chips = buildChips({ pageUrl: tab.url, frames, sniffed: stored[key] || [] });
  const unknown = [pageUrl, ...chips.map((c) => c.key)].filter((k) => !_jobIdByKey.has(k));
  await Promise.all(unknown.map(async (k) => {
    try {
      const resp = await daemon.listJobs({ url: k, limit: 1, ...(k === pageUrl ? { kind: PAGE_JOB_KINDS } : {}) });
      _jobIdByKey.set(k, resp.items?.[0]?.id ?? null);
    } catch {
      // daemon down — retried on the next refresh
    }
  }));
  if (seq !== _chipRefreshSeq) return;
  if (tabId !== _chipTabId || pageUrl !== _chipPageUrl) {
    _chipTabId = tabId;
    _chipPageUrl = pageUrl;
    _selectedChip = "page";
  }
  _chips = chips;
  const shownKey = _selectedChip && _selectedChip !== "page" ? _selectedChip : null;
  if (shownKey && !chips.some((c) => c.key === shownKey) && currentRender?.key.startsWith("video-cta:")) {
    // The video vanished while its CTA was up — back to the page.
    _selectChip("page").catch(() => {});
    return;
  }
  _syncChipsToJob(peekActiveJob());
  _renderChipBar();
}

/**
 * Highlight the chip of ``job`` and point transcript.js at its media.
 * @param {import("../lib/api-types.js").JobDetails | null} job
 */
function _syncChipsToJob(job) {
  if (job) {
    if (job.url) _jobIdByKey.set(job.url, job.id);
    _selectedChip = chipKeyForJob(job.url, _chipPageUrl, _chips);
    if (_selectedChip && _chipTabId != null) _selectedByTab.set(_chipTabId, _selectedChip);
    if (_pendingChoiceKey && _selectedChip === _pendingChoiceKey) {
      // The video the reader asked to analyze now has its job.
      _pendingChoiceKey = null;
      _rememberPageChoice(_chipPageUrl, job.id);
    }
  }
  const chip = _chips.find((c) => c.key === _selectedChip);
  _mediaTargetPageUrl = _chipPageUrl;
  transcript.setMediaTarget(
    job && chip && _chipTabId != null
      ? { tabId: _chipTabId, frameId: chip.frameId, duration: chip.duration }
      : null,
  );
  _renderChipBar();
}

/**
 * Show a chip: its job, or the no-summary / CTA state when it has none.
 * @param {string} key "page" or a video chip key
 */
async function _selectChip(key) {
  const seq = ++_loadSeq;  // a newer view intent supersedes this one
  if (_chipTabId != null) _selectedByTab.set(_chipTabId, key);
  _selectedChip = key;
  const jobKey = key === "page" ? _chipPageUrl : key;
  let jobId = _jobIdByKey.get(jobKey);
  if (jobId === undefined && jobKey) {
    try {
      const resp = await daemon.listJobs({ url: jobKey, limit: 1, ...(key === "page" ? { kind: PAGE_JOB_KINDS } : {}) });
      jobId = resp.items?.[0]?.id ?? null;
      _jobIdByKey.set(jobKey, jobId);
    } catch {
      jobId = null;
    }
    // Something else (tab switch, another chip, a job load) took over while
    // listJobs was in flight — don't clear or paint over it.
    if (seq !== _loadSeq) return;
  }
  if (jobId) {
    if (peekActiveJob()?.id !== jobId) await loadAndRender(jobId);
    else _syncChipsToJob(peekActiveJob());
    return;
  }
  setActiveJob(null);
  clearChat();
  _selectedChip = key;
  if (key === "page") {
    renderState({ mode: "no-summary", url: _chipPageUrl });
  } else {
    const chip = _chips.find((c) => c.key === key);
    if (chip) renderState({ mode: "video-cta", chip });
  }
  _renderChipBar();
  _scrollTopForSwitch();
}

/** After a tab switch: re-open the chip last selected in that tab. */
async function _restoreRememberedChip() {
  const tabId = _chipTabId;
  const want = tabId != null ? _selectedByTab.get(tabId) : null;
  if (!want || want === "page") return;
  await refreshChips();
  if (_chipTabId !== tabId || _selectedChip !== "page") return;
  if (_chips.some((c) => c.key === want)) await _selectChip(want);
}

function _renderChipBar() {
  if (!chipBarEl) return;
  if (!_chips.length) {
    if (_chipBarSig !== "") {
      _chipBarSig = "";
      chipBarEl.innerHTML = "";
      chipBarEl.hidden = true;
    }
    return;
  }
  const items = [
    { key: "page", icon: "📄", label: "Page", duration: null, playing: false },
    ..._chips.map((c) => ({
      key: c.key,
      icon: c.type === "youtube" ? "▶" : "🎬",
      label: c.label,
      duration: c.duration,
      playing: c.playing,
    })),
  ];
  const html = items.map((it) => {
    const jobKey = it.key === "page" ? _chipPageUrl : it.key;
    const cls = [
      "video-chip",
      it.key === _selectedChip ? "video-chip--active" : "",
      _jobIdByKey.get(jobKey) ? "" : "video-chip--nojob",
      it.playing ? "video-chip--playing" : "",
    ].filter(Boolean).join(" ");
    const dur = formatDuration(it.duration);
    return `<button type="button" class="${cls}" data-chip-key="${escapeHtml(it.key)}" title="${escapeHtml(it.label)}">`
      + `<span class="video-chip__icon" aria-hidden="true">${it.icon}</span>`
      + `<span class="video-chip__label">${escapeHtml(it.label)}</span>`
      + (dur ? `<span class="video-chip__dur">${dur}</span>` : "")
      + `</button>`;
  }).join("");
  if (html === _chipBarSig) return;
  _chipBarSig = html;
  chipBarEl.innerHTML = html;
  chipBarEl.hidden = false;
}

chipBarEl?.addEventListener("click", (ev) => {
  const btn = /** @type {HTMLElement} */ (ev.target).closest("[data-chip-key]");
  if (!btn) return;
  const key = /** @type {HTMLElement} */ (btn).dataset.chipKey || "page";
  _pendingChoiceKey = null;
  if (key === "page") {
    _rememberPageChoice(_chipPageUrl, null);
  } else {
    const jobId = _jobIdByKey.get(key);
    if (jobId) _rememberPageChoice(_chipPageUrl, jobId);
    else _pendingChoiceKey = key;
  }
  _selectChip(key).catch((e) => console.warn("[TLDR] chip select", e));
});

// ---------------------------------------------------------------------------
// Tab switching (Summary | Transcript)
//
// Two buttons in #tab-nav, two panes (#pane-summary / #pane-transcript). The
// Transcript tab button is hidden by transcript.js when the active job's
// kind doesn't have a meaningful transcript (page / pdf). When the user
// switches to it the first time for a given job, transcript.js lazy-loads
// the body via GET /jobs/{id}/transcript.
// ---------------------------------------------------------------------------

const summaryTabBtn = /** @type {HTMLButtonElement | null} */ (document.getElementById("tab-summary"));
const transcriptTabBtn = /** @type {HTMLButtonElement | null} */ (document.getElementById("tab-transcript"));
const summaryPaneEl = /** @type {HTMLElement | null} */ (document.getElementById("pane-summary"));
const transcriptPaneEl = /** @type {HTMLElement | null} */ (document.getElementById("pane-transcript"));

/**
 * @param {"summary" | "transcript"} which
 * @param {{ byUser?: boolean }} [opts] the reader's own click / shortcut —
 *   remembered for this job and brings back that tab's last scroll position
 */
function switchTab(which, opts = {}) {
  if (!summaryTabBtn || !transcriptTabBtn || !summaryPaneEl || !transcriptPaneEl) return;
  const wantSummary = which === "summary";
  const already = summaryPaneEl.classList.contains("tab-pane--active") === wantSummary;
  // Before the panes flip: a transcript restore must hold the transcript's
  // forced scroll before onTabShow can render.
  if (opts.byUser && !already) resume.noteTab(which, true);
  summaryTabBtn.classList.toggle("tab--active", wantSummary);
  transcriptTabBtn.classList.toggle("tab--active", !wantSummary);
  summaryTabBtn.setAttribute("aria-selected", String(wantSummary));
  transcriptTabBtn.setAttribute("aria-selected", String(!wantSummary));
  summaryPaneEl.classList.toggle("tab-pane--active", wantSummary);
  transcriptPaneEl.classList.toggle("tab-pane--active", !wantSummary);
  // Show/hide via the active class — tab-pane is display:none by default.
  if (wantSummary) {
    transcript.onTabHide();
  } else {
    transcript.onTabShow();
  }
}

summaryTabBtn?.addEventListener("click", () => switchTab("summary", { byUser: true }));
transcriptTabBtn?.addEventListener("click", () => switchTab("transcript", { byUser: true }));

// Cmd+F (Ctrl+F off-mac) while the panel has focus → find in transcript.
// Only claimed when the shown job has a transcript; otherwise the browser
// keeps its own find-in-page behaviour.
const _isMac = /Mac|iPhone|iPad/i.test(navigator.platform);
document.addEventListener("keydown", (ev) => {
  if (ev.key !== "f" && ev.key !== "F") return;
  const mod = _isMac ? ev.metaKey && !ev.ctrlKey : ev.ctrlKey && !ev.metaKey;
  if (!mod || ev.altKey || ev.shiftKey) return;
  if (!transcript.canSearch()) return;
  ev.preventDefault();
  if (!transcriptPaneEl?.classList.contains("tab-pane--active")) switchTab("transcript", { byUser: true });
  transcript.focusSearch();
});

// ---------------------------------------------------------------------------
// Library → side panel search hand-over
//
// Opening a job from a filtered library list also writes
// chrome.storage.session["transcriptSearchHandoff:<windowId>"] = {jobId, query} in the
// SAME storage.set as activeJob:<windowId> (library/app.js openInSidePanel). It is
// one-shot: removed from storage as soon as the panel reads it, then held
// here until setActiveJob shows that job (dropped if another job is shown
// first or after SEARCH_HANDOFF_TTL_MS; applied at once if it is
// already shown). Jobs without a transcript (page / pdf) ignore it.
// ---------------------------------------------------------------------------

/** Hand-overs older than this are dropped instead of applied late. */
const SEARCH_HANDOFF_TTL_MS = 15000;

/** @type {{jobId: string, query: string, at: number} | null} */
let _pendingSearchHandoff = null;

/** @param {unknown} raw */
async function _receiveSearchHandoff(raw) {
  // Park the hand-over synchronously, before any await, so it is pending
  // even if setActiveJob for that job runs while the remove() is in flight.
  const h = /** @type {{jobId?: unknown, query?: unknown} | null} */ (raw);
  if (h && typeof h.jobId === "string" && typeof h.query === "string" && h.query.trim()) {
    const handoff = { jobId: h.jobId, query: h.query, at: Date.now() };
    if (_lastBroadcastJobId === handoff.jobId) {
      _applySearchHandoff(handoff);
    } else {
      _pendingSearchHandoff = handoff;
    }
  }
  const windowId = await _windowIdReady;
  if (windowId != null) await chrome.storage.session.remove(searchHandoffKey(windowId));
}

/** @param {{jobId: string, query: string}} handoff */
function _applySearchHandoff(handoff) {
  if (!transcript.canSearch()) return;  // page / pdf — silently ignored
  // The hand-over owns the scroll position, not a saved one (resume.js).
  resume.noteSearchHandoff(handoff.jobId);
  switchTab("transcript");
  transcript.setSearchQuery(handoff.query);
}

// ---------------------------------------------------------------------------
// Timecode link handler — click on a [MM:SS] link in the summary.
//
// Two flavours:
//   - YouTube (data-tldr-video-id): focus the YouTube tab if open, seek the
//     <video> element directly. Otherwise open a new tab at the timestamped
//     URL — YouTube's player honours the `t=` query param.
//   - Generic media (data-tldr-media-page-url): focus the page tab if open,
//     try to seek the first <video>/<audio> element on the page via
//     executeScript. Otherwise open the URL with the `#t=Ns` media-fragment
//     in the href — works for direct media file URLs natively; on regular
//     pages the user has to scrub manually but they at least land on the
//     right page.
//
// Delegated on summaryEl so it works across dynamic rerenders.
// ---------------------------------------------------------------------------

// Delegated on ``document.body`` so it works in BOTH panes: timecode links
// appear inside the summary (#summary), inside chat bubbles (#chat-messages),
// AND inside the transcript view (#pane-transcript). A handler bound to
// summaryEl misses the latter and the click falls through to the generic
// external-link handler — which opens a fresh tab instead of seeking the
// already-open one.
document.body.addEventListener("click", (ev) => {
  const a = /** @type {HTMLElement} */ (ev.target).closest("a[data-tldr-seconds]");
  if (!a || ev.button !== 0 || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
  ev.preventDefault();
  const el = /** @type {HTMLElement} */ (a);
  const seconds = Number(el.dataset.tldrSeconds);
  const videoId = el.dataset.tldrVideoId || "";
  const mediaPageUrl = el.dataset.tldrMediaPageUrl || "";
  const fallbackUrl = /** @type {HTMLAnchorElement} */ (a).href;
  _openTimecode({ videoId, mediaPageUrl, seconds, fallbackUrl }).catch((err) =>
    console.warn("[TLDR] timecode open failed:", err),
  );
});

/**
 * Find an already-open tab for ``url``: YouTube by video id (any host/path
 * form), everything else by `normalizeUrl` (tracking params / non-route
 * fragments ignored) — see `pickTabForUrl` in lib/url.js. Tabs in this
 * panel's own window win over other windows.
 *
 * @param {string} url
 * @returns {Promise<chrome.tabs.Tab | undefined>}
 */
async function _findTab(url) {
  try {
    const [tabs, windowId] = await Promise.all([chrome.tabs.query({}), _windowIdReady]);
    return pickTabForUrl(tabs, url, windowId);
  } catch {
    return undefined;
  }
}

/**
 * Whether the chip's stored media target still shows the chip's page and
 * media: the tab exists, its URL still matches the page the chip was built
 * for, and (when a duration is known) its main media still matches it.
 * A tab that navigated away must not get seeked.
 *
 * @param {import("./transcript.js").MediaTarget} target
 * @returns {Promise<chrome.tabs.Tab | null>}
 */
async function _verifiedMediaTargetTab(target) {
  const pageUrl = _mediaTargetPageUrl;
  if (!pageUrl) return null;
  const tab = await chrome.tabs.get(target.tabId).catch(() => null);
  if (!tab || !sameMediaPage(tab.url, pageUrl)) return null;
  const range = transcript.expectedMediaRange();
  if (range) {
    const best = await probeTab(target.tabId, range, transcript.mediaTargetFrames()).catch(() => null);
    if (!best || !best.info.matches) return null;
  }
  return tab;
}

/**
 * Focus ``tab`` (bring its window to the front and activate it).
 *
 * @param {chrome.tabs.Tab} tab
 */
async function _focusTab(tab) {
  if (tab.windowId !== undefined) {
    await chrome.windows.update(tab.windowId, { focused: true });
  }
  await chrome.tabs.update(/** @type {number} */ (tab.id), { active: true });
}

/**
 * Seek to ``seconds`` on the source page if it's open, else open a new tab.
 *
 * For YouTube: lookup is by video id (handled inside ``_findTab``).
 * For generic media: lookup is by canonical page URL.
 * Either way the seek targets the page's *main* media element, chosen
 * across all frames by ``seekTab`` (lib/media-frames.js): longest finite
 * duration wins, so iframe-embedded players are reached and pre-roll ads
 * in a second <video> are skipped (when the job's duration is known, a
 * duration-matching element wins outright). Play state is left as-is.
 *
 * @param {{ videoId: string, mediaPageUrl: string, seconds: number, fallbackUrl: string }} opts
 */
async function _openTimecode({ videoId, mediaPageUrl, seconds, fallbackUrl }) {
  // Job opened from a video chip: seek THAT chip's element/frame in its tab
  // (an embed's kind=youtube job must not navigate to youtube.com).
  // Only if the tab still shows the chip's page/media — otherwise fall
  // through to the URL-based lookup.
  const target = transcript.getMediaTarget();
  const tab = target ? await _verifiedMediaTargetTab(target) : null;
  if (target && tab) {
    try {
      await _focusTab(tab);
      await seekTab(
        target.tabId, seconds, transcript.expectedMediaRange(), transcript.mediaTargetFrames(),
      );
      return;
    } catch {
      // tab gone — fall through to the URL-based lookup
    }
  }
  const lookupUrl = videoId ? fallbackUrl : mediaPageUrl || fallbackUrl;
  const existing = await _findTab(lookupUrl);
  if (existing?.id !== undefined) {
    await _focusTab(existing);
    await seekTab(existing.id, seconds, transcript.expectedMediaRange());
    return;
  }
  // No matching tab — open a new one at the correct timestamp.
  chrome.tabs.create({ url: fallbackUrl });
}

// ---------------------------------------------------------------------------
// Title link handler — click on the job title switches to the source tab if
// it is already open, otherwise opens a new tab.  Mirrors the timecode link
// behaviour.  Delegated on summaryEl so it works across dynamic rerenders.
// ---------------------------------------------------------------------------

summaryEl.addEventListener("click", (ev) => {
  const a = /** @type {HTMLElement} */ (ev.target).closest(".job-title a");
  // Only intercept plain left-clicks — let ctrl/cmd/middle-click fall through
  // to the browser's native "open in new tab" behaviour.
  if (!a || ev.button !== 0 || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
  ev.preventDefault();
  const url = /** @type {HTMLAnchorElement} */ (a).href;
  _openUrl(url).catch((err) =>
    console.warn("[TLDR] title open failed:", err),
  );
});

// ---------------------------------------------------------------------------
// Generic external-link handler — catches every `<a href>` anywhere in the
// side panel that isn't a timecode marker or the job-title link (those have
// their own handlers above with custom focus/seek logic).
//
// Why this exists: links produced by `marked` (both in the summary body and
// in assistant chat bubbles) have no `target` attribute, and Chrome side
// panels can't navigate top-level, so a plain anchor click is a silent no-op
// in the side panel iframe. We translate every click into
// `chrome.tabs.create()` so external URLs reliably open in a new browser tab.
//
// Attached to ``document.body`` so the handler covers BOTH ``#summary`` and
// ``#chat-messages`` — markdown rendering happens in both surfaces.
//
// Skips ``javascript:``, ``#``-only, and empty hrefs — those are not
// external navigation and shouldn't be hijacked.
// ---------------------------------------------------------------------------

document.body.addEventListener("click", (ev) => {
  const target = /** @type {HTMLElement} */ (ev.target);
  const a = /** @type {HTMLAnchorElement | null} */ (target.closest("a[href]"));
  if (!a) return;
  // Skip anchors that the timecode / title handlers already own.
  if (a.dataset.tldrSeconds !== undefined) return;
  if (a.closest(".job-title")) return;
  // Honour modifier keys / non-left clicks — browser default already DTRT.
  if (ev.button !== 0 || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;

  const raw = a.getAttribute("href") || "";
  // In-page anchors and javascript: shouldn't open a new tab.
  if (!raw || raw.startsWith("#") || raw.startsWith("javascript:")) return;
  const href = a.href;  // resolved absolute URL
  if (!href) return;
  ev.preventDefault();
  chrome.tabs.create({ url: href }).catch((err) =>
    console.warn("[TLDR] external link open failed:", err),
  );
});

/**
 * Focus an existing tab already showing ``url``, or open a new tab.
 *
 * @param {string} url
 */
async function _openUrl(url) {
  const existing = await _findTab(url);
  if (existing?.id !== undefined) {
    await _focusTab(existing);
    return;
  }
  chrome.tabs.create({ url });
}

// Monotonic version of the latest tab switch the side panel has acknowledged.
// background.js increments its counter on every syncSidepanelForTab; we drop
// any message with an older version so out-of-order listJobs completions
// can't act on a tab the user has already left.
let lastTabVersion = 0;

chrome.runtime.onMessage.addListener((msg) => {
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "set-active-tab") {
    // Another window's tab sync — its own panel handles it. Versions are
    // compared only among this window's messages.
    _isMyWindow(msg.windowId).then((mine) => {
      if (!mine) return;
      if (typeof msg.version === "number" && msg.version < lastTabVersion) return;
      if (typeof msg.version === "number") lastTabVersion = msg.version;
      return handleSetActiveTab(msg);
    }).catch((e) =>
      console.error("[TLDR] set-active-tab", e),
    );
  } else if (msg.type === "job-created") {
    handleJobCreated(msg).catch((e) =>
      console.error("[TLDR] job-created", e),
    );
  } else if (msg.type === "extraction-error") {
    handleExtractionError(msg.error).catch((e) =>
      console.error("[TLDR] extraction-error handling", e),
    );
  }
});

/**
 * A job failed to even get created (content-script injection failed, or the
 * background service worker's POST /jobs threw). Most causes deserve the
 * plain error box same as before — but "the daemon isn't running" is the
 * exact first-impression bug this file's welcome screen exists to fix: a
 * brand new install with nothing configured yet used to land here and show
 * the same red box a broken year-old install would. Route to the welcome
 * screen instead when this looks like that case AND we've never seen the
 * daemon answer /health before (see `_gateIdleOnHealth`'s docstring for why
 * a returning user still gets the classic error, not the welcome screen).
 *
 * @param {string | undefined} rawError
 */
async function handleExtractionError(rawError) {
  const message = rawError || "Failed to extract page content.";
  if (isDaemonUnreachable(message)) {
    const { daemonEverReachable } = await chrome.storage.local.get("daemonEverReachable");
    if (!daemonEverReachable) {
      renderState({ mode: "welcome", step: "daemon", health: null });
      return;
    }
  }
  renderState({ mode: "error", message });
}

/**
 * The user just submitted a job. background.js broadcasts this every time
 * POST /jobs returns, with `shouldSwitch=true` when the source tab is still
 * the active one (no hijack). Library also sends it on retry/open with
 * shouldSwitch=true to follow that job explicitly.
 *
 * Why this and not just `chrome.storage.onChanged` on activeJob:<windowId>:
 *   storage.onChanged is debounced — setting the same value twice (e.g.
 *   re-clicking summarize on a deduped URL) won't fire a second time, so
 *   the panel could miss a re-show. The broadcast always fires.
 *
 * @param {{jobId?:string, url?:string, shouldSwitch?:boolean, windowId?:number, existing?:boolean}} msg
 */
async function handleJobCreated(msg) {
  if (msg.jobId && msg.url) {
    _jobIdByKey.set(msg.url, msg.jobId);
    _renderChipBar();
  }
  if (!msg.jobId || !msg.shouldSwitch) return;
  // Switch only when addressed to this panel's window.
  if (!(await _isMyWindow(msg.windowId))) return;
  await _showOpenedJob(msg.jobId, msg);
}

/**
 * Show the job a toolbar click / tab-sync record points at. When it was
 * already finished (``existing``: the click only reopened the panel), the
 * video chip's job last chosen on that page wins, same as on a tab switch
 * (handleSetActiveTab) and in bootstrap — otherwise reopening the panel
 * would always land on the page's own summary.
 * @param {string} jobId
 * @param {{ url?: string | null, existing?: boolean }} from
 */
async function _showOpenedJob(jobId, { url, existing }) {
  let id = jobId;
  if (existing && url) {
    const seq = _loadSeq;
    id = (await _rememberedPageJob(url)) || jobId;
    if (seq !== _loadSeq) return;  // bootstrap / a tab switch decided meanwhile
  }
  if (peekActiveJob()?.id === id) return;  // already showing it
  await loadAndRender(id);
}

eventStream.subscribe((event) => {
  if (event.type === "job") {
    handleJobEvent(event);
  } else if (event.type === "done" || event.type === "error") {
    if (event.job_id) {
      activeJobIds.delete(event.job_id);
      setBadge(activeJobIds.size);
    }
  }
});

/** @param {{action: string, job: any}} event */
function handleJobEvent(event) {
  const j = event.job;
  if (!j?.id) return;
  // Translation-progress pings are NOT job-state mutations — they piggyback
  // on the job-event channel for fan-out but their payload describes the
  // translation row (kind="transcript_translation", status="running", …).
  // Merging those fields into the Job would clobber kind and status,
  // hiding the Transcript tab and confusing the summary view. transcript.js
  // owns chip updates; the badge / patch logic here ignores them.
  if (event.action === "translation_updated") return;
  // Chat queues questions per job until it is done (any job, shown or not).
  if (event.action === "deleted") noteJobStatus(j.id, "failed", "The job was deleted.");
  else noteJobStatus(j.id, j.status, j.error);
  if (event.action === "deleted") {
    activeJobIds.delete(j.id);
    streamAccCache.delete(j.id);
    for (const [k, id] of _jobIdByKey) if (id === j.id) _jobIdByKey.delete(k);
    // The daemon dropped page memories pointing at it; mirror that.
    for (const [u, id] of _pageChoice) if (id === j.id) _pageChoice.set(u, null);
  } else if (j.status === "queued" || j.status === "running") {
    activeJobIds.add(j.id);
  } else {
    activeJobIds.delete(j.id);
  }
  setBadge(activeJobIds.size);
  // For YouTube the daemon seeds title with the video id and only fills the
  // canonical title once yt-dlp metadata returns mid-pipeline. That update
  // arrives as a job_event — patch the streaming view in place so the user
  // doesn't stare at "9Pipy0h0VJk" until the summary lands.
  patchActiveJobIfMatches(event).catch(() => {});
}

/** @param {{action: string, job: any}} event */
async function patchActiveJobIfMatches(event) {
  const j = event.job;
  if (!j?.id || event.action === "deleted") return;
  // In-memory only — never resurrect a job the panel deliberately cleared.
  const active = peekActiveJob();
  if (!active || active.id !== j.id) return;
  const merged = { ...active, ...j };
  setActiveJob(merged);
  if (j.title) {
    const link = summaryEl.querySelector(".job-title a");
    if (link) link.textContent = j.title;
  }
}

chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== "session") return;
  if (_chipTabId != null && changes[`sniff:${_chipTabId}`]) {
    _scheduleChipRefresh();
  }
  _windowIdReady.then((windowId) => {
    if (windowId == null) return;
    // Only this window's keys (lib/active-job.js). Hand-over first, so it is
    // pending by the time setActiveJob runs for that job.
    const handoff = changes[searchHandoffKey(windowId)];
    if (handoff?.newValue) {
      _receiveSearchHandoff(handoff.newValue).catch((e) =>
        console.error("[TLDR] search hand-over", e),
      );
    }
    const change = changes[activeJobKey(windowId)];
    const id = change?.newValue?.jobId;
    if (!id) return;
    // Tab sync re-pointing at the page job while a video chip of that same
    // page is shown — not a real switch.
    if (_selectedChip && _selectedChip !== "page" && id === _jobIdByKey.get(_chipPageUrl)) return;
    // Already showing it (the broadcast usually got here first) is a no-op.
    _showOpenedJob(id, change.newValue).catch((e) => console.error("[TLDR] storage.onChanged", e));
  }).catch(() => {});
});

bootstrap().catch((e) => {
  console.error("[TLDR] sidepanel bootstrap", e);
  renderState({ mode: "error", message: stringifyError(e) });
});

async function bootstrap() {
  const windowId = await _windowIdReady;
  /** @type {{jobId?: string | null, url?: string | null, existing?: boolean} | undefined} */
  let state;
  /** @type {unknown} */
  let handoff;
  if (windowId != null) {
    const got = await chrome.storage.session.get([activeJobKey(windowId), searchHandoffKey(windowId)]);
    state = got[activeJobKey(windowId)];
    handoff = got[searchHandoffKey(windowId)];
  }
  // Panel opened by the library click itself — pick the hand-over up here.
  if (handoff) await _receiveSearchHandoff(handoff);
  await seedBadge();
  _startChipPoll();
  refreshChips().catch((e) => console.warn("[TLDR] chips", e));
  let activeJobId = state?.jobId || null;
  let activeUrl = state?.url || null;
  const panelTab = await _panelTab().catch(() => undefined);
  const tabPageUrl = panelTab?.url && /^https?:/i.test(panelTab.url) ? normalizeUrl(panelTab.url) : null;
  if (!state) {
    // No tab sync has happened for this window yet (fresh window, or state
    // cleaned up) — resolve this window's active tab directly.
    if (tabPageUrl) {
      activeUrl = tabPageUrl;
      try {
        const resp = await daemon.listJobs({ url: activeUrl, kind: PAGE_JOB_KINDS, limit: 1 });
        activeJobId = resp.items?.[0]?.id ?? null;
      } catch {
        // daemon down — fall through to the health gate
      }
    }
  }
  // The tab-sync record for this very page (not a job the reader just
  // created / opened from the Library): the video chip's job last chosen
  // on this page (persisted, survives a browser restart) wins. Not over a
  // page job a toolbar click just started (existing === false).
  if (!handoff && tabPageUrl && (!state || (state.url === tabPageUrl && state.existing !== false))) {
    const remembered = await _rememberedPageJob(tabPageUrl);
    if (remembered) activeJobId = remembered;
  }
  // A tab switch / job load raced bootstrap — it already decided the view.
  if (_loadSeq !== 0 || peekActiveJob()) return;
  if (activeJobId) {
    // An existing job takes precedence over the health gate below — if it's
    // cached and done, there's nothing to warn about; if loading it fails,
    // loadAndRender's own error path (existing behaviour) handles that.
    await loadAndRender(activeJobId);
    return;
  }
  const handled = await _gateIdleOnHealth(activeUrl || undefined);
  if (handled || _loadSeq !== 0) return;
  if (activeUrl) renderState({ mode: "no-summary", url: activeUrl });
}

// ---------------------------------------------------------------------------
// First-run welcome screen — gates the idle ("no job for this tab") view
// behind GET /health so a fresh install sees setup guidance instead of the
// same error box a broken long-time install gets. See welcome.js for the
// rendered content and extension.md's "Side panel lifecycle" section for
// the full reasoning.
// ---------------------------------------------------------------------------

/**
 * Probe /health once. Never throws — an unreachable daemon IS one of the
 * three outcomes this module cares about, not something callers need to
 * catch separately.
 *
 * @returns {Promise<{ ok: true, health: import("../lib/api-types.js").HealthResponse } | { ok: false, error: unknown }>}
 */
async function _probeHealth() {
  try {
    const health = await daemon.health({ signal: AbortSignal.timeout(5000) });
    return { ok: true, health };
  } catch (error) {
    return { ok: false, error };
  }
}

/**
 * Gate an idle render (no active job for the current tab) behind GET
 * /health. Three-way split, all derived from one probe:
 *
 *   - daemon unreachable, `daemonEverReachable` never set → this is a
 *     fresh install with nothing configured yet: render the welcome
 *     screen's step 1 (install the daemon).
 *   - daemon unreachable, `daemonEverReachable` already set → a long-time
 *     user whose daemon just crashed/stopped. Showing "Welcome to TLDR"
 *     to them would be wrong (see welcome.js's module docstring), so this
 *     renders the SAME "error" state (and therefore the same
 *     `classifyError` "The daemon isn't running" hint) a failed job would
 *     have shown — no new copy, no new logic, just surfaced proactively
 *     instead of waiting for a click to fail first.
 *   - daemon reachable but `llm_backend_reachable === false` → welcome
 *     screen's step 2 (pick a model), regardless of history: the daemon
 *     answering at all already rules out "never installed anything".
 *   - everything fine → returns false; caller renders its normal idle view.
 *
 * @param {string | undefined} url
 * @returns {Promise<boolean>} true if this function already rendered a
 *   state (caller must not also render); false to proceed normally.
 */
async function _gateIdleOnHealth(url) {
  const probe = await _probeHealth();
  if (!probe.ok) {
    const { daemonEverReachable } = await chrome.storage.local.get("daemonEverReachable");
    if (daemonEverReachable) {
      renderState({ mode: "error", message: stringifyError(probe.error) });
    } else {
      renderState({ mode: "welcome", step: "daemon", health: null });
    }
    return true;
  }
  if (probe.health.llm_backend_reachable === false) {
    renderState({ mode: "welcome", step: "model", health: probe.health, url });
    return true;
  }
  return false;
}

/**
 * "Check again" button handler for the welcome screen — re-runs the same
 * gate and falls back to the normal "no summary yet" idle view once
 * everything's ready, without requiring the user to close/reopen the panel.
 *
 * @param {string | undefined} url
 */
async function _recheckIdleHealth(url) {
  const handled = await _gateIdleOnHealth(url);
  if (!handled) renderState({ mode: "no-summary", url: url || "" });
}

/**
 * Single entry point for tab-follow. Background fires this twice per switch:
 *
 *   phase 1 ({version, url}):           "moving to this tab, jobId unknown yet"
 *   phase 2 ({version, url, jobId}):    "listJobs done — here's the answer"
 *
 * The version filter above (`lastTabVersion`) discards stale phase-2 messages
 * if a newer switch already fired. Everything else is handled by
 * `renderState` idempotency: re-rendering the same state is a no-op, so we
 * don't need a side-flag like the old `domBlankedBySwitch` to remember
 * whether the DOM was wiped.
 *
 * @param {{ version?: number, url: string, jobId?: string | null, tabId?: number }} msg
 */
async function handleSetActiveTab(msg) {
  const { url, jobId } = msg;
  // Same tab + same page while a video chip is shown (window focus came
  // back, …): keep it. background only knows the page job.
  if (_isVideoChipShownFor(msg.tabId, url)) return;
  if (jobId === undefined) _resetChipsForTab(msg.tabId ?? null);
  const active = peekActiveJob();

  if (jobId === undefined) {
    // Phase 1: probe. background still resolving.
    if (active?.url === url) return;   // same tab — keep current view
    ++_loadSeq;  // a late load for the tab we left must not paint over this
    renderState({ mode: "loading" });
    return;
  }

  // Phase 2: definitive answer. A video chip's job the reader last chose
  // on this page (persisted) wins over the page job.
  {
    const seq0 = _loadSeq;
    const remembered = await _rememberedPageJob(url);
    if (seq0 !== _loadSeq || (typeof msg.version === "number" && msg.version !== lastTabVersion)) return;
    if (remembered && remembered !== jobId) {
      await _showTabJob(remembered, peekActiveJob());
      return;
    }
  }
  if (jobId === null) {
    const seq = ++_loadSeq;
    const version = msg.version;
    setActiveJob(null);
    clearChat();
    const handled = await _gateIdleOnHealth(url);
    // A newer switch / chip / load happened during the /health probe.
    if (seq !== _loadSeq || (typeof version === "number" && version !== lastTabVersion)) return;
    if (!handled) renderState({ mode: "no-summary", url });
    _scrollTopForSwitch();
    _restoreRememberedChip().catch(() => {});
    return;
  }
  await _showTabJob(jobId, active);
  _restoreRememberedChip().catch(() => {});
}

/**
 * Phase 2 with a resolved page job.
 * @param {string} jobId
 * @param {import("../lib/api-types.js").JobDetails | null} active
 */
async function _showTabJob(jobId, active) {
  if (active && active.id === jobId) {
    // Same job — render from in-memory. renderState idempotency keeps this
    // a no-op when nothing changed (window focus restored on the same tab
    // shouldn't flicker), and replaces a loading skeleton from phase 1.
    //
    // BUT: the cache can be stale in two ways — non-terminal status, or
    // terminal status with a missing payload (see `isCacheStale` for why).
    // Fall back to the cached view if the refresh fails.
    if (isCacheStale(active)) {
      const seq = _loadSeq;
      const refreshed = await refreshActiveJob();
      if (refreshed) return;
      if (seq !== _loadSeq || peekActiveJob()?.id !== active.id) return;
    }
    renderFromJob(active);
    return;
  }
  await loadAndRender(jobId);
}

/**
 * Whether the cached active-job representation is too stale to render off
 * directly — caller should refresh from the daemon before rendering.
 *
 * Two cases count as stale:
 *
 * 1. **Non-terminal status.** The daemon may have advanced past the
 *    cached stage while the side panel was paused (window minimised
 *    throttles SSE), so the cache could under-report progress.
 *
 * 2. **Terminal status with missing payload.** This happens when
 *    `patchActiveJobIfMatches` receives a `job_event` (a lightweight
 *    JobSummary that has `status="done"` but no `summary_md`) and the
 *    per-job SSE "done" frame that *does* carry the content is dropped —
 *    typically because the side panel was throttled mid-stream by a
 *    window minimise. `renderFromJob` then sees `status="done" &&
 *    !summary_md` and falls through to the streaming placeholder,
 *    re-rendering the "Queued for transcription" view over a job that
 *    actually finished hours ago.
 *
 * @param {import("../lib/api-types.js").JobDetails | null | undefined} j
 */
function isCacheStale(j) {
  if (!j) return false;
  if (j.status !== "done" && j.status !== "failed") return true;
  if (j.status === "done" && !j.summary_md) return true;
  if (j.status === "failed" && !j.error) return true;
  return false;
}

/**
 * Re-fetch the currently-shown job from the daemon and re-render via
 * `renderFromJob`. Returns false if there's no active job or the fetch
 * failed (caller is responsible for any fallback).
 *
 * Why this exists: the side panel subscribes to GET /events for live
 * streaming state, but events that fire while the panel is throttled
 * (most commonly: window minimised → Chrome pauses SSE → /events "done"
 * arrives into a stalled fetch reader) are lost — EventSource has no
 * server-side replay. Without an explicit refresh, a streaming job
 * that finished during the pause is stuck on "queued"/"running" forever
 * even though the daemon long since wrote summary_md.
 *
 * Idempotent: `renderState` short-circuits when nothing changed, so
 * calling this when the job really is still streaming costs one HTTP
 * round-trip and zero DOM mutations.
 *
 * That `renderState` idempotency (see `_stateKey`'s `streaming:${job.id}`,
 * unaffected by anything else about the job) means `renderFromJob` below
 * is a no-op whenever we're already showing this job's streaming view —
 * deliberately, so a background refresh never resets the live timeline or
 * drops the SSE subscription. But it also means a queued job's
 * `whisper_queue_position` would never repaint after this refresh: nothing
 * publishes an event when OTHER jobs ahead of this one drain from the
 * Whisper queue (see error-hints.js's `describeQueuedDetail` docstring),
 * so the only chance to notice a moved-up position is a refresh like this
 * one. Re-run `_renderQueuedHint` directly — it talks straight to the
 * `#queued-hint` div, bypassing `renderState`'s idempotency gate — instead
 * of adding a new polling loop.
 *
 * @returns {Promise<boolean>}
 */
async function refreshActiveJob() {
  const active = peekActiveJob();
  if (!active) return false;
  const seq = _loadSeq;
  try {
    const fresh = await daemon.getJob(active.id, { signal: AbortSignal.timeout(8000) });
    // The panel moved on (another job / tab / chip) while getJob ran — the
    // late answer for the old job must not paint over the current view.
    // "true" = handled, so callers don't fall back to rendering it either.
    if (seq !== _loadSeq || peekActiveJob()?.id !== active.id) return true;
    setActiveJob(fresh);
    renderFromJob(fresh);
    if (fresh.progress_stage === "queued") {
      _renderQueuedHint(fresh.id, fresh.progress_stage, fresh.queued_reason);
    }
    return true;
  } catch (err) {
    console.warn("[TLDR] refresh active job failed", err);
    return false;
  }
}

// When the side panel becomes visible again (window restored from minimise,
// most often), any /events messages that landed during the pause are gone —
// the daemon only ever pushes live, no server-side replay. Two things may
// have gone stale:
//   1. The currently-shown job — could be stuck on "queued"/"running" even
//      though it actually finished while we were away.
//   2. The processing badge counter — could over-count if "done" events for
//      OTHER jobs were lost during the pause.
// Refresh both. Terminal cached state never changes so the refresh is
// skipped there for free.
//
// Independent from background.js's tab-sync because that path early-returns
// for non-summarizable tabs (Library, chrome://, …), so a user staring at
// Library when they un-minimise gets no `set-active-tab` and would
// otherwise stay stuck on the cached streaming view.
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState !== "visible") {
    _stopChipPoll();
    return;
  }
  _startChipPoll();
  refreshChips().catch(() => {});
  seedBadge().catch(() => {});
  if (isCacheStale(peekActiveJob())) refreshActiveJob();
});

/**
 * Pick the right renderState mode based on a job's current status.
 * Used wherever we have a job in hand and want "show this job, whatever
 * state it's in" without re-implementing the switch four times.
 *
 * @param {import("../lib/api-types.js").JobDetails} job
 */
function renderFromJob(job) {
  if (job.status === "done" && job.summary_md) {
    renderState({ mode: "done", job, content: job.summary_md });
  } else if (job.status === "failed") {
    renderState({ mode: "error", message: job.error || "Job failed.", job });
  } else {
    renderState({ mode: "streaming", job });
  }
}

// Latest loadAndRender call wins — a slower getJob for a job the user has
// already moved away from (e.g. chip switch racing a tab-sync load) must
// not render over the newer one.
let _loadSeq = 0;

/** @param {string} jobId */
async function loadAndRender(jobId) {
  const seq = ++_loadSeq;
  const isSwitch = peekActiveJob()?.id !== jobId;
  renderState({ mode: "loading" });
  // On a genuine switch, reset scroll to the top so the user sees the new
  // title / summary from the start (otherwise we may be parked deep in the
  // previous job's chat). A reload of the same job keeps the reader's place.
  if (isSwitch) _scrollTopForSwitch();

  // Safety net: if getJob hangs (daemon down, dead service worker, …) the
  // user gets a real error after 8s instead of an indefinite spinner.
  let job;
  try {
    job = await daemon.getJob(jobId, { signal: AbortSignal.timeout(8000) });
  } catch (err) {
    console.error("[TLDR] getJob failed", err);
    if (seq === _loadSeq) renderState({ mode: "error", message: stringifyError(err) });
    return;
  }
  if (seq !== _loadSeq) return;
  setActiveJob(job);

  // Pull chat history in parallel with summary rendering.
  loadHistory(jobId).catch((e) => console.warn("[TLDR] message history failed", e));

  renderFromJob(job);
  // Back to where the reader left it (waits for late content itself).
  resume.restoreActiveTab(job);
}

// ---------------------------------------------------------------------------
// Single source of truth for the summary pane.
//
// `renderState({mode, ...})` owns the triplet (`summaryEl.innerHTML`, the
// stage badge, chat enablement) for every state the pane can be in. Callers
// describe the new state declaratively; this function does the DOM writes,
// the secondary state plumbing, and the stream subscription teardown.
//
// Idempotent via `currentRender.key` — calling with the same state twice is
// a no-op, which matters for `streaming` (re-entering would drop the live
// subscription and reset the timeline) and `done` (would re-render the same
// markdown for no reason). State transitions still always render.
// ---------------------------------------------------------------------------

/** @typedef {(
 *   | { mode: "loading" }
 *   | { mode: "no-summary", url: string }
 *   | { mode: "welcome", step: "daemon" | "model", health: import("../lib/api-types.js").HealthResponse | null, url?: string }
 *   | { mode: "error", message: string, job?: import("../lib/api-types.js").JobDetails | null }
 *   | { mode: "done", job: import("../lib/api-types.js").JobDetails, content: string }
 *   | { mode: "streaming", job: import("../lib/api-types.js").JobDetails }
 *   | { mode: "video-cta", chip: import("../lib/page-videos.js").VideoChip }
 * )} ViewState */

/** @type {{ key: string } | null} */
let currentRender = null;

/** @param {ViewState} state */
function renderState(state) {
  const key = _stateKey(state);
  if (currentRender?.key === key) return;
  currentRender = { key };

  // Every state transition drops any live subscription from the previous
  // state. Streaming re-attaches its own below.
  abortActiveStream();

  switch (state.mode) {
    case "loading":
      summaryEl.innerHTML = `
        <div class="status-block">
          <div class="spinner" aria-hidden="true"></div>
          <p>Loading…</p>
        </div>
      `;
      setStage(null);
      syncChatEnabled(false);
      return;

    case "no-summary":
      summaryEl.innerHTML = `
        <div class="placeholder-block">
          <p class="muted small url-line">${escapeHtml(state.url || "")}</p>
          <button class="summarize-btn" type="button">Summarize this page</button>
        </div>
      `;
      _bindSummarizeButton();
      setStage(null);
      syncChatEnabled(false);
      return;

    case "video-cta": {
      const c = state.chip;
      let host = "";
      try {
        host = new URL(c.frameUrl || c.mediaUrl || c.key).hostname;
      } catch {}
      const dur = formatDuration(c.duration);
      summaryEl.innerHTML = `
        <div class="placeholder-block">
          <p><strong>${escapeHtml(c.label)}</strong></p>
          <p class="muted small">${escapeHtml([host, dur].filter(Boolean).join(" · "))}</p>
          <button class="summarize-btn" type="button">Analyze this video</button>
        </div>
      `;
      const btn = /** @type {HTMLButtonElement | null} */ (summaryEl.querySelector(".summarize-btn"));
      btn?.addEventListener("click", async () => {
        btn.disabled = true;
        btn.textContent = "Starting…";
        try {
          await chrome.runtime.sendMessage({ type: "analyze-video", tabId: _chipTabId, chip: c });
        } catch (err) {
          renderState({ mode: "error", message: stringifyError(err) });
        }
      });
      setStage(null);
      syncChatEnabled(false);
      return;
    }

    case "welcome": {
      const view = buildWelcomeView(state.step, state.health, {
        onCheckAgain: () => _recheckIdleHealth(state.url),
        onOpenOptions: () => chrome.runtime.openOptionsPage(),
      });
      summaryEl.innerHTML = "";
      summaryEl.appendChild(view);
      setStage(null);
      syncChatEnabled(false);
      return;
    }

    case "error": {
      const titleHtml = _titleHtml(state.job || null);
      const retryHtml = state.job?.id
        ? `<button class="retry-btn" data-retry-id="${escapeHtml(state.job.id)}">Retry</button>`
        : "";
      summaryEl.innerHTML = `
        ${titleHtml}
        <div class="status-block error">
          <p><strong>Error.</strong></p>
          <div class="error-hint"></div>
          ${retryHtml}
        </div>
      `;
      // Fire-and-forget: fills in the .error-hint div once GET /health
      // (best-effort) comes back. Never blocks the raw-text fallback,
      // which is built synchronously below.
      _renderErrorHint(state.message).catch((e) =>
        console.warn("[TLDR] error hint rendering failed:", e),
      );
      _bindRetryButton(state.job || null);
      setStage(null);
      syncChatEnabled(false);
      return;
    }

    case "done": {
      const titleHtml = _titleHtml(state.job);
      const html = renderMarkdown(state.content || "_(empty summary)_", state.job);
      summaryEl.innerHTML = `${titleHtml}<div class="markdown-body">${html}</div>`;
      setStage(null);
      syncChatEnabled(true);
      // Fire-and-forget: attaches a "look" affordance next to any [MM:SS]
      // marker that lands near one of this job's own deixis moments.
      // Never fetches a frame itself — only on click (see the function).
      _attachMomentAffordances(state.job).catch((err) =>
        console.warn("[TLDR] moment affordance setup failed:", err),
      );
      return;
    }

    case "streaming": {
      const titleHtml = _titleHtml(state.job);
      summaryEl.innerHTML =
        `${titleHtml}` +
        `<ul class="timeline" id="phase-timeline"></ul>` +
        `<div class="queued-hint" id="queued-hint" hidden></div>` +
        `<div class="markdown-body" id="summary-stream"></div>`;
      _attachStreamSubscription(state.job);
      // Chat stays enabled while streaming: daemon QA requires status=done,
      // so chat.js queues these questions per job and sends them when the
      // job reports done (noteJobStatus).
      syncChatEnabled(true);
      return;
    }
  }
}

/** @param {ViewState} state */
function _stateKey(state) {
  switch (state.mode) {
    case "loading":    return "loading";
    case "no-summary": return `no-summary:${state.url || ""}`;
    case "welcome":    return `welcome:${state.step}:${state.health?.llm_backend_error || ""}`;
    case "error":      return `error:${state.job?.id || ""}:${state.message}`;
    case "done":       return `done:${state.job.id}:${state.content?.length ?? 0}`;
    case "streaming":  return `streaming:${state.job.id}`;
    case "video-cta":  return `video-cta:${state.chip.key}`;
  }
}

// ---------------------------------------------------------------------------
// "Look" affordance — on-demand video frames for a summary line whose
// [MM:SS] marker sits on a moment the speaker pointed at the video's
// picture (see daemon GET/POST /jobs/{id}/moments|frames,
// daemon/src/workers/deixis.py). Nothing is fetched until the user clicks.
//
// Only FEW summary lines should ever earn this — see
// MOMENT_MATCH_TOLERANCE_SECONDS below for why 10s, with the measured
// counts that justify it.
//
// A marker can ALSO land on a moment the pre-summarization frame-analysis
// step already looked at and judged relevant — JobDetails.moment_findings
// (see api-types.js's MomentFinding). Those frames are rendered
// automatically, no click needed, using the exact same matching (same
// tolerance, same nearest-neighbor pick — see _nearestMoment) that decides
// whether a marker earns a "look" button at all. A marker matched to a
// stored finding does NOT also get a button: the frame is already on
// screen, so offering to fetch it again would be redundant. See
// _attachMomentAffordances.
// ---------------------------------------------------------------------------


/**
 * Attach a "look" button next to every `[MM:SS]` timecode link in the
 * rendered summary that lands within `MOMENT_MATCH_TOLERANCE_SECONDS` of
 * one of this job's own deixis moments. Cheap no-op for jobs that can
 * never have moments (page/PDF) — skips the network call entirely.
 *
 * Before any of that: markers that match an already-stored
 * `JobDetails.moment_findings` entry get that finding's frame rendered
 * automatically (no click, no fetch — the daemon already ran the vision
 * step and persisted the result) and are excluded from the button pass
 * below, so the same moment never gets both a rendered frame AND a
 * redundant "fetch this for me" button.
 *
 * @param {import("../lib/api-types.js").JobDetails} job
 */
async function _attachMomentAffordances(job) {
  if (job.kind !== "youtube" && job.kind !== "media") return;
  const container = summaryEl.querySelector(".markdown-body");
  if (!container) return;
  const anchors = /** @type {HTMLAnchorElement[]} */ (
    Array.from(container.querySelectorAll("a[data-tldr-seconds]"))
  );
  if (anchors.length === 0) return;

  // Findings without a usable frame_url (the schema's documented
  // defence-in-depth null case) can't be rendered — treat them as if no
  // finding existed for this moment, so the marker still falls through to
  // the on-demand "look" button below instead of silently showing nothing.
  const findings = (job.moment_findings || []).filter((f) => f.frame_url);
  const claimed = new Set();
  if (findings.length > 0) {
    const base = await daemon.baseUrl();
    for (const a of anchors) {
      const seconds = Number(a.dataset.tldrSeconds);
      if (!Number.isFinite(seconds)) continue;
      const finding = _nearestMoment(findings, seconds);
      if (!finding) continue;
      _renderStoredFinding(a, job, finding, base);
      claimed.add(a);
    }
  }

  const remaining = anchors.filter((a) => !claimed.has(a));
  if (remaining.length === 0) return;

  /** @type {import("../lib/api-types.js").DeixisMoment[]} */
  let moments;
  try {
    moments = (await daemon.getMoments(job.id)).items;
  } catch (err) {
    console.warn("[TLDR] failed to load deixis moments:", err);
    return;
  }
  if (!moments || moments.length === 0) return;

  for (const a of remaining) {
    const seconds = Number(a.dataset.tldrSeconds);
    if (!Number.isFinite(seconds)) continue;
    const match = _nearestMoment(moments, seconds);
    if (match) _insertLookAffordance(a, job, match);
  }
}

/**
 * Nearest item in `items` (by `.seconds`) to `seconds`, within
 * `MOMENT_MATCH_TOLERANCE_SECONDS` — shared by both the DeixisMoment list
 * (drives which markers earn a "look" button) and the MomentFinding list
 * (drives which markers get a frame rendered automatically). One
 * tolerance, one nearest-neighbor rule, for both call sites.
 *
 * @template {{ seconds: number }} T
 * @param {T[]} items
 * @param {number} seconds
 * @returns {T | null}
 */
function _nearestMoment(items, seconds) {
  let best = null;
  let bestDist = Infinity;
  for (const m of items) {
    const dist = Math.abs(m.seconds - seconds);
    if (dist <= MOMENT_MATCH_TOLERANCE_SECONDS && dist < bestDist) {
      best = m;
      bestDist = dist;
    }
  }
  return best;
}

/**
 * Render a stored `MomentFinding`'s frame under the bullet/paragraph whose
 * `[MM:SS]` marker matched it — no fetch, no click; `frame_url` is already
 * known from `JobDetails.moment_findings`. Reuses `buildFrameRow` (the
 * same renderer the on-demand "look" affordance and QA frames use)
 * instead of a second one. The finding's own prose (`finding`) is
 * deliberately never printed into the page — the summary text was already
 * written with it in its prompt — it only goes on the image's `alt`/
 * `title` so it stays available to screen readers and on hover.
 *
 * @param {HTMLAnchorElement} anchor
 * @param {import("../lib/api-types.js").JobDetails} job
 * @param {import("../lib/api-types.js").MomentFinding} finding
 * @param {string} baseUrl
 */
function _renderStoredFinding(anchor, job, finding, baseUrl) {
  const ref = {
    seconds: finding.seconds,
    timecode: finding.timecode,
    phrase: finding.phrase,
    frame_url: /** @type {string} */ (finding.frame_url),
  };
  const row = buildFrameRow(job, [ref], baseUrl);
  row.classList.add("look-frame-row");
  const img = row.querySelector("img");
  if (img) {
    img.alt = finding.finding;
    img.title = finding.finding;
  }
  // Same placement rule as the on-demand row (see _handleLookClick):
  // under the WHOLE bullet/paragraph, not mid-sentence right after the
  // marker.
  const block = anchor.closest("li, p") || anchor.parentElement || anchor;
  block.insertAdjacentElement("afterend", row);
}

// Small camera-ish glyph (a well-worn open-source icon shape, redrawn here
// as plain inline SVG — no icon library, no emoji) for the "look" button.
const _LOOK_ICON_SVG =
  '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" ' +
  'stroke="currentColor" stroke-width="2" stroke-linecap="round" ' +
  'stroke-linejoin="round" aria-hidden="true">' +
  '<rect x="3" y="3" width="18" height="18" rx="2"></rect>' +
  '<circle cx="8.5" cy="8.5" r="1.5"></circle>' +
  '<polyline points="21 15 16 10 5 21"></polyline>' +
  "</svg>";

// Swapped in on a successful fetch. A plain checkmark, not the camera —
// the button STAYS next to the marker (see _handleLookClick) so its shape
// changing is the signal that this one already produced the row below it,
// distinct from every still-clickable camera icon elsewhere in the summary.
const _LOOK_DONE_ICON_SVG =
  '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" ' +
  'stroke="currentColor" stroke-width="2.5" stroke-linecap="round" ' +
  'stroke-linejoin="round" aria-hidden="true">' +
  '<polyline points="20 6 9 17 4 12"></polyline>' +
  "</svg>";

// How many of the fetched frames to actually render inline, per moment
// category — the full set workers/frames.py extracted (5 by default)
// always stays on disk and reachable via GET /jobs/{id}/frames/... either
// way; this only controls what gets shown in the summary.
//
// OBJECT candidates are, per workers/deixis.py's own category docs, "worth
// ONE good frame" — a ~1fps sample of the same still shot read as one
// picture printed several times over, which is exactly the noise the
// owner's rule rejects (and wrapped a bullet list apart in practice). Show
// exactly one — the QA LOOK step already does the same for this reason.
//
// ACTION candidates are documented as "worth several CONSECUTIVE frames" —
// a demonstrated motion genuinely reads better as a short sequence than a
// single freeze-frame. 3 is enough to show progression (start/mid/end of
// the fetched batch, via _pickRepresentativeFrames) without reintroducing
// the same wrap-the-layout-apart problem a full 5 caused.
const FRAMES_SHOWN_BY_CATEGORY = { object: 1, action: 3 };

/**
 * Pick a representative subset of `items` to render, per
 * FRAMES_SHOWN_BY_CATEGORY. For a single pick, takes the batch's middle
 * frame — workers/frames.py's section window is asymmetric (WINDOW_BEFORE/
 * AFTER) but centered close to the actual moment, so the middle of the
 * fetched sample is the best single stand-in. For a small handful, spreads
 * the picks evenly across the batch (first/mid/last-ish) to show
 * progression rather than clustering at one end.
 *
 * @param {import("../lib/api-types.js").FrameRef[]} items
 * @param {string} category
 * @returns {import("../lib/api-types.js").FrameRef[]}
 */
function _pickRepresentativeFrames(items, category) {
  const want = FRAMES_SHOWN_BY_CATEGORY[category] ?? 1;
  if (items.length <= want) return items;
  if (want <= 1) return [items[Math.floor((items.length - 1) / 2)]];
  const picked = new Set();
  for (let i = 0; i < want; i++) {
    picked.add(Math.round((i * (items.length - 1)) / (want - 1)));
  }
  return [...picked].sort((a, b) => a - b).map((i) => items[i]);
}

/**
 * @param {HTMLAnchorElement} anchor
 * @param {import("../lib/api-types.js").JobDetails} job
 * @param {import("../lib/api-types.js").DeixisMoment} moment
 */
function _insertLookAffordance(anchor, job, moment) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "look-affordance";
  btn.title = "Show the video frame here";
  btn.setAttribute("aria-label", "Show the video frame here");
  btn.innerHTML = _LOOK_ICON_SVG;
  btn.addEventListener("click", (ev) => {
    // Not nested inside the timecode <a>, so this wouldn't reach the
    // delegated seek handler anyway — stopPropagation is just cheap insurance.
    ev.preventDefault();
    ev.stopPropagation();
    _handleLookClick(btn, anchor, job, moment).catch((err) =>
      console.warn("[TLDR] look-affordance click failed:", err),
    );
  });
  anchor.insertAdjacentElement("afterend", btn);
}

/**
 * Cookies to send along with a "look" frame fetch, mirroring
 * background.js's own per-job-kind cookie collection at job creation:
 * domain-scoped `.youtube.com` for YouTube jobs (broad — YouTube auth
 * cookies aren't reliably scoped to the watch-page URL itself), URL-scoped
 * on the job's own URL otherwise (narrower — avoids leaking unrelated
 * cookies from sibling subdomains when a concrete URL is known). A failure
 * to read cookies must never block the fetch — log and continue with an
 * empty list, same as background.js does.
 *
 * @param {import("../lib/api-types.js").JobDetails} job
 * @returns {Promise<import("../lib/api-types.js").Cookie[]>}
 */
async function _collectLookCookies(job) {
  try {
    return job.kind === "youtube"
      ? await getCookiesForDomain(".youtube.com")
      : await getCookiesForUrl(job.url);
  } catch (err) {
    console.warn("[TLDR] cookies.getAll failed", err);
    return [];
  }
}

/**
 * @param {HTMLButtonElement} btn
 * @param {HTMLAnchorElement} anchor
 * @param {import("../lib/api-types.js").JobDetails} job
 * @param {import("../lib/api-types.js").DeixisMoment} moment
 */
async function _handleLookClick(btn, anchor, job, moment) {
  if (btn.disabled) return;
  _clearLookError(btn);
  btn.disabled = true;
  btn.classList.add("look-affordance--pending");
  try {
    const cookies = await _collectLookCookies(job);
    const { items } = await daemon.fetchMomentFrames(job.id, moment.seconds, cookies);
    const base = await daemon.baseUrl();
    const chosen = _pickRepresentativeFrames(items, moment.category);
    const row = buildFrameRow(job, chosen, base);
    row.classList.add("look-frame-row");
    // Insert under the WHOLE bullet/paragraph, not mid-sentence right
    // after the marker — the anchor can sit mid-sentence with more text
    // (and its closing punctuation) still to come. Falls back to the
    // anchor's parent for markup shapes without an enclosing li/p.
    const block = anchor.closest("li, p") || anchor.parentElement || anchor;
    block.insertAdjacentElement("afterend", row);

    // Deliberate end state: the button STAYS right next to the marker
    // (so the marker keeps visible context for what produced the row) but
    // is permanently disabled — a second click must not silently
    // re-fetch — and swaps to a checkmark so its own shape tells the user
    // this exact marker is the one that produced the row below the bullet.
    btn.classList.remove("look-affordance--pending");
    btn.classList.add("look-affordance--done");
    btn.innerHTML = _LOOK_DONE_ICON_SVG;
    btn.title = "Frame shown below";
    btn.setAttribute("aria-label", "Frame shown below");
    // No re-enable — see above.
  } catch (err) {
    btn.disabled = false;
    btn.classList.remove("look-affordance--pending");
    const raw = stringifyError(err);
    _showLookError(btn, _describeLookError(raw), raw);
  }
}

/**
 * Map a `POST /jobs/{id}/frames` failure to a short, actionable sentence.
 * `raw` is `daemon-client.js`'s `request()`-built error message
 * (`"<status> <statusText>: <body>"`, where `<body>` is the daemon's raw
 * response text — usually `{"detail": "..."}`) — see the cases the route
 * actually raises in `daemon/src/api/jobs.py`'s `fetch_moment_frames`:
 * 404 (no matching moment / job not found), 400 (EXTERNAL moment — not
 * reachable from the UI since `GET /moments` never offers one), 409 (no
 * source url, or the per-job frame budget already spent), 502 (the section
 * download itself failed, wrapping whatever yt-dlp said).
 *
 * The sign-in case isn't its own HTTP status — it's yt-dlp's own "Please
 * sign in." text arriving inside a 502 (see workers/frames.py). Checked
 * first since after cookie-forwarding (frame-fetch cookies are no longer
 * always `None`) this is squarely the user's own YouTube session, not a
 * bug — so it gets its own, actionable message rather than falling into
 * the generic 502 fallback.
 *
 * @param {string} raw
 * @returns {string}
 */
function _describeLookError(raw) {
  if (/sign[\s-]?in/i.test(raw)) {
    // Report what happened, not why: yt-dlp's "Please sign in." shows up
    // both when YouTube genuinely rejects the session and when the
    // cookies simply never reached yt-dlp — we can't tell which from here,
    // so no diagnosis, and no instruction the user may not be able to act on.
    return "Couldn't fetch the frame — YouTube blocked the download for this video.";
  }
  const statusMatch = raw.match(/^(\d{3})\b/);
  const statusCode = statusMatch ? Number(statusMatch[1]) : null;
  if (statusCode === 409) {
    return "This job's frame budget is already used up — no more frames can be fetched for it.";
  }
  if (statusCode === 404) {
    return "That moment could not be found for this job.";
  }
  return "Could not fetch the video frame.";
}

/** @param {HTMLButtonElement} btn */
function _clearLookError(btn) {
  const next = btn.nextElementSibling;
  if (next?.classList.contains("look-affordance-error")) next.remove();
}

/**
 * @param {HTMLButtonElement} btn
 * @param {string} message     - short, human-readable sentence shown inline
 * @param {string} [rawDetail] - full original error text, kept reachable via
 *   `title` for debugging (never discarded, just not rendered inline)
 */
function _showLookError(btn, message, rawDetail) {
  _clearLookError(btn);
  const span = document.createElement("span");
  span.className = "look-affordance-error";
  span.textContent = message;
  if (rawDetail) span.title = rawDetail;
  btn.insertAdjacentElement("afterend", span);
}

/**
 * @param {import("../lib/api-types.js").JobDetails | null} job
 */
function _titleHtml(job) {
  if (!job?.title) return "";
  const safeUrl = escapeHtml(job.url);
  const safeTitle = escapeHtml(job.title);
  const altHtml = _altSourcesHtml(job);
  return `<h2 class="job-title"><a href="${safeUrl}" target="_blank" rel="noopener">${safeTitle}</a></h2>${altHtml}`;
}

/**
 * "Wrong source?" chip for media jobs with multiple candidates on the
 * source page. Read-only for now — clicking expands a list of the other
 * candidates with their labels + URLs so the user can SEE we picked
 * something else, but switching requires manual "Process this page" on
 * another tab (Phase 2 wires actual one-click switch + old-job delete).
 *
 * @param {import("../lib/api-types.js").JobDetails | null} job
 * @returns {string}
 */
function _altSourcesHtml(job) {
  const alts = job?.alt_media_candidates || [];
  if (alts.length === 0) return "";
  const items = alts
    .map((c) => {
      const label = escapeHtml(c.label || c.media_url);
      const kind = escapeHtml(c.kind || "media");
      const url = escapeHtml(c.media_url);
      return `<li class="alt-source-item">
        <span class="alt-source-kind">${kind}</span>
        <span class="alt-source-label">${label}</span>
        <code class="alt-source-url">${url}</code>
      </li>`;
    })
    .join("");
  const count = alts.length;
  const word = count === 1 ? "source" : "sources";
  return `<details class="alt-sources">
    <summary>Wrong source? ${count} other ${word} on this page</summary>
    <ul class="alt-source-list">${items}</ul>
    <p class="alt-sources-hint muted small">
      Picker coming next — for now: open the right one in its own tab and re-run.
    </p>
  </details>`;
}

function _bindSummarizeButton() {
  const btn = /** @type {HTMLButtonElement | null} */ (
    summaryEl.querySelector(".summarize-btn")
  );
  if (!btn) return;
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    btn.textContent = "Starting…";
    try {
      // windowId: summarize THIS window's active tab, not the last-focused one.
      await chrome.runtime.sendMessage({ type: "summarize-active-tab", windowId: await _windowIdReady });
    } catch (err) {
      console.error("[TLDR] summarize-active-tab failed", err);
      renderState({ mode: "error", message: stringifyError(err) });
    }
  });
}

/** @param {import("../lib/api-types.js").JobDetails | null} job */
function _bindRetryButton(job) {
  const btn = /** @type {HTMLButtonElement | null} */ (summaryEl.querySelector(".retry-btn"));
  if (!btn) return;
  btn.addEventListener("click", async () => {
    const id = btn.dataset.retryId;
    if (!id) return;
    btn.setAttribute("disabled", "true");
    const seq = _loadSeq;
    // Only act if the panel still shows this job's error (no switch meanwhile).
    const stillHere = () => seq === _loadSeq && (peekActiveJob()?.id ?? null) === (job?.id ?? null);
    try {
      await daemon.retryJob(id);
      // Job left `failed`: questions parked on it go back to pending (chat.js)
      // even if the SSE status event is missed.
      noteJobRetried(id);
      if (stillHere()) await loadAndRender(id);
    } catch (err) {
      console.error("[TLDR] retry failed", err);
      btn.removeAttribute("disabled");
      if (stillHere()) renderState({ mode: "error", message: stringifyError(err), job });
    }
  });
}

/**
 * Fills the `.error-hint` div from the current "error" render with a
 * human-readable explanation (see lib/error-hints.js) above the raw text,
 * which always stays available under a "Technical details" `<details>`.
 *
 * GET /health feeds the "model backend unreachable"/"auth" branches — a
 * short timeout so a dead daemon (which can't answer /health either)
 * doesn't leave this hanging; a failed probe just means those two
 * branches can't fire, not that the whole hint is skipped.
 *
 * Built with textContent/createElement throughout, not innerHTML: `message`
 * and `health.llm_backend_error` both come from the daemon/backend, i.e.
 * untrusted input.
 *
 * @param {string} message
 */
async function _renderErrorHint(message) {
  const container = summaryEl.querySelector(".error-hint");
  if (!container) return; // state moved on before this ran

  /** @type {import("../lib/api-types.js").HealthResponse | null} */
  let health = null;
  try {
    health = await daemon.health({ signal: AbortSignal.timeout(6000) });
  } catch {
    health = null;
  }

  // The view may have moved on to a different render while /health was
  // in flight (retry, job switch, …) — bail rather than paint a stale
  // hint into a container that isn't the current one any more.
  if (summaryEl.querySelector(".error-hint") !== container) return;

  const hint = classifyError(message, health);
  container.textContent = "";

  if (hint) {
    const titleP = document.createElement("p");
    titleP.className = "error-hint-title";
    const strong = document.createElement("strong");
    strong.textContent = hint.title;
    titleP.appendChild(strong);
    container.appendChild(titleP);

    const explanationP = document.createElement("p");
    explanationP.className = "muted small";
    explanationP.textContent = hint.explanation;
    container.appendChild(explanationP);

    if (hint.action?.kind === "open-options") {
      const actionBtn = document.createElement("button");
      actionBtn.type = "button";
      actionBtn.className = "error-hint-action";
      actionBtn.textContent = hint.action.label;
      actionBtn.addEventListener("click", () => chrome.runtime.openOptionsPage());
      container.appendChild(actionBtn);
    }
  }

  const details = document.createElement("details");
  details.className = "error-hint-details";
  const summaryNode = document.createElement("summary");
  summaryNode.textContent = "Technical details";
  details.appendChild(summaryNode);
  const rawP = document.createElement("p");
  rawP.textContent = message;
  details.appendChild(rawP);
  container.appendChild(details);
}

/**
 * Wire up the live event-stream subscription for a streaming job. Expects
 * `summaryEl` to already contain the streaming skeleton (timeline + stream
 * div). The unsubscribe handle goes into `activeStreamUnsubscribe`; any
 * later `renderState(...)` (or explicit `abortActiveStream`) tears it down.
 *
 * No second SSE connection is opened — we filter the global event stream by
 * job_id. This keeps each side panel at exactly one long-lived connection
 * and avoids running into Chrome's 6-per-origin HTTP/1.1 cap.
 *
 * @param {import("../lib/api-types.js").JobDetails} job
 */
function _attachStreamSubscription(job) {
  const timelineEl = /** @type {HTMLElement} */ (document.getElementById("phase-timeline"));
  const streamEl = /** @type {HTMLElement} */ (document.getElementById("summary-stream"));
  const initialStage = job.progress_stage || "queued";
  // Only meaningful when initialStage === "queued" — see
  // JobDetails.queued_reason (api-types.js) and Job.queued_reason
  // (daemon storage/db.py). Cold GET /jobs/{id} now carries this, so a
  // reopened panel can explain a parked job the same as a live one.
  const initialDetail = job.queued_reason ?? undefined;

  /** @type {Array<{stage:string, detail:(string|undefined), status:"active"|"done"|"failed", error?:string, percent?:(number|null)}>} */
  const phases = [];
  const initialPercent = job.progress_percent ?? null;
  pushOrUpdatePhase(phases, initialStage, initialDetail, initialPercent);
  renderTimeline(timelineEl, phases);

  // Restore any text accumulated before this subscription started.
  // Priority: module-level cache (exact, no gap — same browser session,
  // panel re-opened) > server-side partial_summary (works after browser
  // restart, may miss a few tokens between the getJob fetch and subscribe).
  let acc = streamAccCache.get(job.id) || job.partial_summary || "";
  let firstDelta = acc.length === 0;
  /** @type {number | null} */
  let rafId = null;
  setStage(initialStage, initialDetail, initialPercent);
  // Cold-load detail: job.queued_reason (only ever set while
  // status === "queued") reuses the exact same describeQueuedDetail path
  // a live "stage" event drives below — see _renderQueuedHint's docstring.
  _renderQueuedHint(job.id, initialStage, initialDetail);

  if (acc) {
    timelineEl.classList.add("timeline--collapsed");
    streamEl.innerHTML = renderMarkdown(acc, job);
  }

  // rAF throttle: multiple delta events in the same JS task batch collapse
  // into one DOM write per frame.
  const scheduleRender = () => {
    if (rafId !== null) return;
    rafId = requestAnimationFrame(() => {
      rafId = null;
      // Drag-select in progress: keep accumulating, flush on release.
      if (acc && !isPointerHeld()) {
        noteBeforeContentUpdate();  // nothing to scroll yet → reader is at the bottom
        patchChildren(streamEl, renderMarkdown(acc, job));
        followScrollToEnd();  // only while the reader sits at the bottom
      }
    });
  };
  const cancelRender = () => {
    if (rafId !== null) { cancelAnimationFrame(rafId); rafId = null; }
  };
  // Flush text held back during a drag-select. Unsubscribed together with
  // the event subscription so a torn-down stream never writes stale DOM.
  const offRelease = onPointerRelease(scheduleRender);

  const unsubEvents = eventStream.subscribe((ev) => {
    if (ev.job_id !== job.id) return;
    if (ev.type === "stage") {
      const percent = ev.percent ?? null;
      setStage(ev.stage, ev.detail, percent);
      // Not necessarily the last row: a stage resumed after "paused" is reused.
      const activeIdx = phases.findIndex((p) => p.status === "active");
      const active = phases[activeIdx];
      if (percent !== null && isPercentOnlyUpdate(active, ev.stage, ev.detail || undefined)) {
        // Percent tick: patch the text only — a full renderTimeline would
        // restart the dots animation every second.
        active.percent = percent;
        updatePhasePercent(timelineEl, activeIdx, percent);
        return;
      }
      pushOrUpdatePhase(phases, ev.stage, ev.detail || undefined, percent);
      renderTimeline(timelineEl, phases);
      _renderQueuedHint(job.id, ev.stage, ev.detail);
    } else if (ev.type === "delta") {
      if (firstDelta) {
        markAllDone(phases);
        renderTimeline(timelineEl, phases);
        timelineEl.classList.add("timeline--collapsed");
        firstDelta = false;
      }
      acc += ev.delta;
      streamAccCache.set(job.id, acc);
      scheduleRender();
    } else if (ev.type === "done") {
      cancelRender();
      streamAccCache.delete(job.id);
      const content = ev.content || acc;
      // Render from the freshest known job state, not the `job` parameter
      // captured when this subscription started — that closure still
      // carries whatever title/fields were true at subscribe time, and for
      // YouTube specifically that's the seeded video-id title (see
      // patchActiveJobIfMatches, which patches the DOM directly but never
      // touched this closure). `peekActiveJob()` is a synchronous read of
      // the same in-memory cache patchActiveJobIfMatches keeps current, so
      // this can't race a later event the way an async re-fetch could.
      const cur = peekActiveJob();
      const stillActive = cur?.id === job.id;
      const freshJob = stillActive ? { ...cur, status: "done", summary_md: content } : { ...job, status: "done", summary_md: content };
      // Persist summary_md into the in-memory active-job cache: a later
      // renderFromJob(active) (window restore, tab switch back) would
      // otherwise see status="done" with summary_md=null (the daemon's
      // job_event publishes JobSummary without summary_md) and fall
      // through to the streaming placeholder. Only touch the shared cache
      // when this subscription's job is still the active one — otherwise
      // the panel has since switched to a different job and writing here
      // would clobber ITS state.
      if (stillActive) setActiveJob(freshJob);
      noteJobStatus(job.id, "done");
      renderState({ mode: "done", job: freshJob, content });
    } else if (ev.type === "error") {
      cancelRender();
      streamAccCache.delete(job.id);
      const error = ev.error || "Error";
      // Same reasoning as the "done" branch — render from the freshest
      // known job state (mid-stream patches like the yt-dlp title fill
      // must not be lost) rather than the closure-captured `job`.
      const cur = peekActiveJob();
      const stillActive = cur?.id === job.id;
      const freshJob = stillActive ? { ...cur, status: "failed", error } : { ...job, status: "failed", error };
      if (stillActive) setActiveJob(freshJob);
      noteJobStatus(job.id, "failed", error);
      renderState({ mode: "error", message: error, job: freshJob });
    }
  });
  activeStreamUnsubscribe = () => {
    unsubEvents();
    offRelease();
    cancelRender();
  };
}

// ---------------------------------------------------------------------------
// Phase timeline — accumulating list of stages with done/active/failed icons.
// ---------------------------------------------------------------------------

function pushOrUpdatePhase(phases, stage, detail, percent = null) {
  // Mark every previously-active phase as done before appending/updating;
  // a finished phase drops its (estimated) percent.
  for (const p of phases) {
    if (p.status === "active") { p.status = "done"; p.percent = null; }
  }
  const existing = phases.find((p) => p.stage === stage);
  if (existing) {
    if (detail !== undefined) existing.detail = detail;
    existing.status = "active";
    existing.percent = percent;
  } else {
    phases.push({ stage, detail, status: "active", percent });
  }
}

function markAllDone(phases) {
  for (const p of phases) {
    if (p.status === "active") { p.status = "done"; p.percent = null; }
  }
}

/** Set/clear the "~42%" text of the phase row at ``index`` in place. */
function updatePhasePercent(container, index, percent) {
  const li = container?.children[index];
  if (!li) return;
  const text = formatStagePercent(percent);
  let el = li.querySelector(".phase-percent");
  if (!text) { el?.remove(); return; }
  if (!el) {
    el = document.createElement("span");
    el.className = "phase-detail phase-percent";
    li.querySelector(".phase-label")?.after(el);
  }
  el.textContent = text;
}

function markActiveFailed(phases, error) {
  const last = phases[phases.length - 1];
  if (last) {
    last.status = "failed";
    last.error = error;
  }
}

function renderTimeline(container, phases) {
  if (!container) return;
  container.innerHTML = "";
  for (const p of phases) {
    const li = document.createElement("li");
    li.className = `phase phase--${p.status}`;

    const icon = document.createElement("span");
    icon.className = "phase-icon";
    if (p.status === "done") {
      icon.textContent = "✓";
    } else if (p.status === "failed") {
      icon.textContent = "✕";
    } else {
      // active
      icon.innerHTML =
        `<span class="thinking-dots"><span></span><span></span><span></span></span>`;
    }
    li.appendChild(icon);

    const label = document.createElement("span");
    label.className = "phase-label";
    label.textContent = phaseLabel(p.stage);
    li.appendChild(label);

    const pct = p.status === "active" ? formatStagePercent(p.percent) : "";
    if (pct) {
      const pctEl = document.createElement("span");
      pctEl.className = "phase-detail phase-percent";
      pctEl.textContent = pct;
      li.appendChild(pctEl);
    }

    if (p.status === "failed" && p.error) {
      const err = document.createElement("span");
      err.className = "phase-detail phase-detail--error";
      err.textContent = p.error;
      li.appendChild(err);
    } else if (p.detail) {
      const det = document.createElement("span");
      det.className = "phase-detail";
      det.textContent = p.detail;
      li.appendChild(det);
    }

    container.appendChild(li);
  }
}

/** Map a backend stage name to the phase row label. */
function phaseLabel(stage) {
  switch (stage) {
    case "extracting":         return "Fetching subtitles";
    case "fetching_captions":  return "Fetching captions via yt-dlp";
    case "queued":             return "Queued for transcription";
    case "downloading":        return "Downloading audio";
    case "transcribing":       return "Transcribing audio";
    case "ready":              return "Preparing summary";
    case "summarizing":        return "Summarising";
    case "thinking":           return "Thinking";
    default:                   return stage || "Working";
  }
}

function abortActiveStream() {
  if (activeStreamUnsubscribe) {
    activeStreamUnsubscribe();
    activeStreamUnsubscribe = null;
  }
}

/** @param {string} jobId */
async function loadHistory(jobId) {
  try {
    const { items, qa_in_flight } = await daemon.listMessages(jobId);
    renderHistory(jobId, items, { qaInFlight: !!qa_in_flight });
  } catch (err) {
    console.warn("[TLDR] listMessages failed", err);
    renderHistory(jobId, []);
  }
}

/**
 * @param {string | null} stage
 * @param {string | null | undefined} [detail]
 * @param {number | null | undefined} [percent] - estimated, shown as "~42%"
 */
function setStage(stage, detail, percent) {
  if (!stageBadgeEl) return;
  if (!stage) {
    stageBadgeEl.classList.add("hidden");
    stageBadgeEl.textContent = "";
    return;
  }
  stageBadgeEl.classList.remove("hidden");
  const pct = formatStagePercent(percent);
  const base = pct ? `${stage} ${pct}` : stage;
  stageBadgeEl.textContent = detail ? `${base} · ${detail}` : base;
}

// Monotonic token guarding _renderQueuedHint's async tail (see below): a
// newer call (new stage event, job switch, re-render) always wins over an
// older one that's still awaiting its fetches when it resolves.
let _queuedHintToken = 0;

/**
 * Fills/hides the `#queued-hint` div (see the "streaming" render case)
 * with a human explanation of why a job is PARKED in the "queued" stage
 * — see lib/error-hints.js's `describeQueuedDetail` docstring for why
 * this is a distinct signal/function from the "error" hint. Fed either
 * from a live "stage" event's `detail`, or (cold load) from
 * `JobDetails.queued_reason` — both funnel through this same function so
 * there's exactly one place that renders the explanation text.
 *
 * `describeQueuedDetail` needs more than the bare `detail` string to say
 * something true (see its docstring): whether Whisper is configured at all
 * (`HealthResponse.whisper_configured`) and where this job sits in the
 * Whisper FIFO (`JobDetails.whisper_queue_position`). Neither travels with
 * the live "stage" SSE event itself (`workers/broker.py`'s `stage_event`
 * only ever carries `{stage, detail}`), and the queue position can move
 * while the panel is open (jobs ahead finish or get picked up) with no
 * event announcing that — the daemon never re-fires "queued" for the same
 * job. So this fetches both, once, whenever a "queued" detail needs
 * rendering (cold load AND live event both funnel through here, so both
 * render off the same live snapshot instead of the live path guessing).
 * This is a one-shot fetch tied to a state transition, not a poll — see
 * runbook.md/CLAUDE.md's no-new-polling guidance for why that distinction
 * matters here.
 *
 * Deliberately NOT the red `.status-block.error` styling — the job is
 * waiting, not dead. Built with textContent/createElement: this renders
 * from the daemon's own event stream (and GET /health / GET /jobs/{id}
 * responses), i.e. untrusted input.
 *
 * @param {string} jobId
 * @param {string | null | undefined} stage
 * @param {string | null | undefined} detail
 */
async function _renderQueuedHint(jobId, stage, detail) {
  const el = /** @type {HTMLElement | null} */ (document.getElementById("queued-hint"));
  if (!el) return;

  const myToken = ++_queuedHintToken;

  if (stage !== "queued" || !detail) {
    el.hidden = true;
    el.textContent = "";
    return;
  }

  // Best-effort, best-current-snapshot: either fetch failing just narrows
  // which describeQueuedDetail branch can fire (see its "unknown" branch),
  // never blocks rendering something honest.
  const [health, freshJob] = await Promise.all([
    daemon.health({ signal: AbortSignal.timeout(5000) }).catch(() => null),
    daemon.getJob(jobId, { signal: AbortSignal.timeout(5000) }).catch(() => null),
  ]);

  // A newer call (job switched, stage moved on, panel re-rendered) already
  // took over — don't paint a stale hint over whatever it decided.
  if (myToken !== _queuedHintToken) return;
  if (document.getElementById("queued-hint") !== el) return;

  el.textContent = "";

  const info = describeQueuedDetail({
    detail,
    whisperConfigured: health?.whisper_configured,
    whisperQueuePosition: freshJob?.whisper_queue_position,
  });
  if (!info) {
    el.hidden = true;
    return;
  }
  el.hidden = false;

  const titleP = document.createElement("p");
  titleP.className = "queued-hint-title";
  const strong = document.createElement("strong");
  strong.textContent = info.title;
  titleP.appendChild(strong);
  el.appendChild(titleP);

  const explanationP = document.createElement("p");
  explanationP.className = "muted small";
  explanationP.textContent = info.explanation;
  el.appendChild(explanationP);

  if (info.action?.kind === "open-options") {
    const actionBtn = document.createElement("button");
    actionBtn.type = "button";
    actionBtn.className = "queued-hint-action";
    actionBtn.textContent = info.action.label;
    actionBtn.addEventListener("click", () => chrome.runtime.openOptionsPage());
    el.appendChild(actionBtn);
  }
}

/** @param {number} n */
function setBadge(n) {
  badgeCountEl.textContent = String(n);
  badgeEl.classList.toggle("hidden", n === 0);
}

/**
 * One-shot at startup: ask the daemon which jobs are queued/running so
 * the badge reflects state from before the panel opened. After this the
 * eventStream subscription keeps the count current — no polling.
 */
async function seedBadge() {
  try {
    const resp = await daemon.listJobs({ status: ["queued", "running"], limit: 50 });
    activeJobIds.clear();
    for (const j of resp.items || []) activeJobIds.add(j.id);
    setBadge(activeJobIds.size);
  } catch (err) {
    console.warn("[TLDR] seedBadge failed", err);
  }
}

/** @param {boolean} enabled */
function syncChatEnabled(enabled) {
  if (chatInput) chatInput.disabled = !enabled;
  if (chatSubmit) chatSubmit.disabled = !enabled;
}

