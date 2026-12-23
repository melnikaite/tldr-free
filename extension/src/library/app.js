// Library page controller — browse mode.
//
// Behavior:
//   - On load: daemon.listJobs(), render rows.
//   - Subscribe to GET /events for realtime updates (job created/updated/
//     deleted, workers state). No polling.
//   - Status/kind filters trigger refetch from daemon.
//   - Per-row actions: open in side panel (writes activeJob:<windowId> to session storage,
//     attempts chrome.sidePanel.open), delete (with confirm), retry (failed only).

import { daemon } from "../lib/daemon-client.js";
import { openEventStream } from "../lib/event-stream.js";
import { escapeHtml, formatApproxDuration, stringifyError } from "../lib/utils.js";
import { withStagePercent } from "../lib/stage-progress.js";
import { openSidePanel } from "../lib/browser-compat.js";
import { activeJobKey, searchHandoffKey } from "../lib/active-job.js";

// Library only renders status badges + queue counter — skip the high-volume
// `delta` chatter from running pipelines. `stage` is subscribed only for the
// transcribing percent (~1/s at most), patched into one badge in place.
const eventStream = openEventStream({ types: ["job", "workers", "done", "error", "stage"] });

/** @import { JobImportResponse, JobSummary, JobStatus } from "../lib/api-types.js" */

const tbody = /** @type {HTMLElement} */ (
  document.querySelector("#jobs tbody")
);
const filterStatus = /** @type {HTMLSelectElement} */ (
  document.getElementById("filter-status")
);
const filterKind = /** @type {HTMLSelectElement} */ (
  document.getElementById("filter-kind")
);
const filterSearch = /** @type {HTMLInputElement | null} */ (
  document.getElementById("filter-search")
);
/** @type {JobSummary[]} */
let allJobs = [];
// Total matching jobs on the daemon, from the last JobListResponse.total —
// may exceed allJobs.length since listJobs() caps at 500. Used only to
// caveat "everything loaded is selected" in the selection bar; never to
// drive a "select everything" action.
let lastTotal = 0;

filterStatus.addEventListener("change", () => refetch());
filterKind.addEventListener("change", () => refetch());

// Debounce the search box — one refetch per pause in typing, not one per
// keystroke. 300ms is short enough to feel live, long enough that a normal
// typing cadence doesn't fire a request per character.
const SEARCH_DEBOUNCE_MS = 300;
let searchDebounceId = /** @type {number | null} */ (null);
filterSearch?.addEventListener("input", () => {
  if (searchDebounceId !== null) clearTimeout(searchDebounceId);
  searchDebounceId = setTimeout(() => {
    searchDebounceId = null;
    refetch();
  }, SEARCH_DEBOUNCE_MS);
});

// ---------------------------------------------------------------------------
// Multi-select (export bundle) — selection is a Set of job ids kept here in
// module state. render() rebuilds tbody.innerHTML from scratch each time, so
// the checked state is re-applied (renderRow) and the set pruned (render)
// on every pass rather than trusting the DOM to remember it.
// ---------------------------------------------------------------------------

/** @type {Set<string>} */
const selectedIds = new Set();
// Job id of the last row checkbox the user clicked directly (not via
// shift-range) — the anchor for shift-click range selection. Stored as an
// id, not an index: the Library is live (handleJobEvent does
// `allJobs.unshift(j)` for newly created jobs), so an index captured at one
// click can point at a different row by the next click. Resolved back to an
// index at click time instead.
/** @type {string | null} */
let lastClickedId = null;

const selectAllCheckbox = /** @type {HTMLInputElement | null} */ (
  document.getElementById("select-all")
);
const selectionBar = document.getElementById("selection-bar");
const selectionCountEl = document.getElementById("selection-count");
const selectionWarningEl = document.getElementById("selection-warning");
const exportBtn = /** @type {HTMLButtonElement | null} */ (
  document.getElementById("export-btn")
);
const clearSelectionBtn = document.getElementById("clear-selection-btn");
const bulkDeleteBtn = /** @type {HTMLButtonElement | null} */ (
  document.getElementById("bulk-delete-btn")
);
let exportInFlight = false;
let bulkDeleteInFlight = false;

selectAllCheckbox?.addEventListener("change", () => {
  if (selectAllCheckbox.checked) {
    for (const j of allJobs) selectedIds.add(j.id);
  } else {
    for (const j of allJobs) selectedIds.delete(j.id);
  }
  render();
});

clearSelectionBtn?.addEventListener("click", () => {
  selectedIds.clear();
  lastClickedId = null;
  render();
});

exportBtn?.addEventListener("click", async () => {
  const exportableIds = allJobs
    .filter((j) => selectedIds.has(j.id) && j.status === "done")
    .map((j) => j.id);
  if (exportableIds.length === 0 || exportInFlight) return;
  exportInFlight = true;
  updateSelectionBar();
  try {
    const blob = await daemon.exportJobs(exportableIds);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `tldr-export-${todayDateStamp()}.zip`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    // Don't revoke immediately: `a.click()` only *starts* the download —
    // Chrome hands it off to the download manager asynchronously, and an
    // object URL revoked before that handoff completes can end up pointing
    // at nothing, silently dropping the download (worst on the large
    // bundles this matters most for). A short delay lets the browser grab
    // the bytes first; the object URL is cheap to keep alive that long.
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    selectedIds.clear();
    lastClickedId = null;
    render();
  } catch (err) {
    alert(`Export failed: ${stringifyError(err)}`);
  } finally {
    exportInFlight = false;
    updateSelectionBar();
  }
});

bulkDeleteBtn?.addEventListener("click", async () => {
  const ids = allJobs.filter((j) => selectedIds.has(j.id)).map((j) => j.id);
  if (ids.length === 0 || bulkDeleteInFlight) return;
  // Unlike Export, bulk delete applies to every selected job regardless of
  // status — the confirm needs to say so unambiguously since it's the
  // irreversible action sitting right next to the harmless one.
  if (!confirm(`Delete ${ids.length} job${ids.length === 1 ? "" : "s"}? This cannot be undone.`)) {
    return;
  }
  bulkDeleteInFlight = true;
  updateSelectionBar();
  try {
    await daemon.deleteJobs(ids);
    selectedIds.clear();
    lastClickedId = null;
    // The daemon's `deleted` job events (via /events) should already prune
    // these rows; refetch() is the backstop in case an event was missed,
    // same pattern as the import flow.
    await refetch();
  } catch (err) {
    alert(`Delete failed: ${stringifyError(err)}`);
  } finally {
    bulkDeleteInFlight = false;
    updateSelectionBar();
  }
});

function todayDateStamp() {
  return new Date().toISOString().slice(0, 10);
}

/**
 * Recompute the header checkbox's checked/indeterminate state and the
 * selection bar's visibility/labels from `selectedIds` + the currently
 * rendered `allJobs`. Called after every render() and after the selection
 * changes without a full re-render (export in-flight toggle).
 */
function updateSelectionBar() {
  if (selectAllCheckbox) {
    if (allJobs.length === 0) {
      selectAllCheckbox.checked = false;
      selectAllCheckbox.indeterminate = false;
    } else {
      const selectedCount = allJobs.filter((j) => selectedIds.has(j.id)).length;
      selectAllCheckbox.checked = selectedCount === allJobs.length;
      selectAllCheckbox.indeterminate =
        selectedCount > 0 && selectedCount < allJobs.length;
    }
  }
  if (!selectionBar || !selectionCountEl || !exportBtn || !selectionWarningEl) return;
  const n = selectedIds.size;
  if (n === 0) {
    selectionBar.classList.add("hidden");
    return;
  }
  selectionBar.classList.remove("hidden");
  const selectedJobs = allJobs.filter((j) => selectedIds.has(j.id));
  const doneCount = selectedJobs.filter((j) => j.status === "done").length;
  const unfinishedCount = selectedJobs.length - doneCount;
  // Honesty check: listJobs() caps at 500 rows, and the header checkbox
  // only ever selects what's loaded. If everything loaded is selected but
  // the daemon has more matching jobs than that, say so — rather than
  // implying "all jobs" were selected. No "select everything" affordance
  // is offered; this is purely a disclosure.
  const allLoadedSelected = allJobs.length > 0 && selectedJobs.length === allJobs.length;
  selectionCountEl.textContent =
    allLoadedSelected && lastTotal > allJobs.length
      ? `${allJobs.length} of ${lastTotal} loaded selected`
      : `${n} selected`;
  exportBtn.textContent = `Export ${doneCount}`;
  exportBtn.disabled = doneCount === 0 || exportInFlight;
  selectionWarningEl.textContent =
    unfinishedCount > 0 ? `${unfinishedCount} unfinished won't be exported` : "";
  if (bulkDeleteBtn) {
    bulkDeleteBtn.textContent = `Delete ${n}`;
    bulkDeleteBtn.disabled = n === 0 || bulkDeleteInFlight;
  }
}

/**
 * Row checkbox click handler — plain click toggles just that row; shift-click
 * extends the last explicitly-clicked row's new state across the range
 * between it and this row (inclusive), same as the familiar file-manager
 * convention.
 * @param {MouseEvent} ev
 */
function onRowCheckboxClick(ev) {
  const cb = /** @type {HTMLInputElement} */ (ev.target);
  const id = cb.dataset.id;
  if (!id) return;
  const idx = allJobs.findIndex((j) => j.id === id);
  if (idx === -1) return;
  const checked = cb.checked;
  // Resolve the anchor to an index NOW, not when it was recorded — allJobs
  // can shift (new jobs unshift onto the front) between the anchor click
  // and this one, so a stale index would range over the wrong rows.
  const anchorIdx =
    lastClickedId !== null ? allJobs.findIndex((j) => j.id === lastClickedId) : -1;
  if (ev.shiftKey && anchorIdx !== -1) {
    const [start, end] = [anchorIdx, idx].sort((a, b) => a - b);
    for (let i = start; i <= end; i++) {
      const jid = allJobs[i].id;
      if (checked) selectedIds.add(jid);
      else selectedIds.delete(jid);
    }
  } else if (checked) {
    selectedIds.add(id);
  } else {
    selectedIds.delete(id);
  }
  lastClickedId = id;
  render();
}

// ---------------------------------------------------------------------------
// Import
// ---------------------------------------------------------------------------

const importBtn = /** @type {HTMLButtonElement | null} */ (
  document.getElementById("import-btn")
);
const importFileInput = /** @type {HTMLInputElement | null} */ (
  document.getElementById("import-file")
);

importBtn?.addEventListener("click", () => importFileInput?.click());

importFileInput?.addEventListener("change", async () => {
  const file = importFileInput.files?.[0];
  if (!file) return;
  if (importBtn) importBtn.disabled = true;
  try {
    const resp = await daemon.importJobs(file);
    await refetch();
    reportImportResult(resp);
  } catch (err) {
    alert(`Import failed: ${stringifyError(err)}`);
  } finally {
    if (importBtn) importBtn.disabled = false;
    // Reset so re-picking the exact same file still fires `change`.
    importFileInput.value = "";
  }
});

/** @param {JobImportResponse} resp */
function reportImportResult(resp) {
  const importedN = resp.imported?.length || 0;
  const skippedN = resp.skipped?.length || 0;
  const failedN = resp.failed?.length || 0;
  const lines = [`Imported ${importedN} job${importedN === 1 ? "" : "s"}`];
  if (skippedN) {
    lines.push(`${skippedN} duplicate${skippedN === 1 ? "" : "s"} skipped`);
  }
  if (failedN) {
    lines.push(`${failedN} failed`);
  }
  showToast(lines.join("\n"), 6000);
}

// ---------------------------------------------------------------------------
// Whisper queue pause/resume
// ---------------------------------------------------------------------------

const queueToggle = /** @type {HTMLButtonElement | null} */ (
  document.getElementById("queue-toggle")
);
const queueToggleLabel = /** @type {HTMLElement | null} */ (
  document.getElementById("queue-toggle-label")
);
/** @type {{paused: boolean, queue_size: number, running: number} | null} */
let queueState = null;

if (queueToggle) {
  queueToggle.addEventListener("click", async () => {
    if (!queueState) return;
    queueToggle.disabled = true;
    try {
      const next = queueState.paused
        ? await daemon.resumeWorkers()
        : await daemon.pauseWorkers();
      applyQueueState(next);
    } catch (err) {
      alert(`Queue control failed: ${stringifyError(err)}`);
    } finally {
      queueToggle.disabled = false;
    }
  });
}

function applyQueueState(state) {
  queueState = state;
  if (!queueToggleLabel || !queueToggle) return;
  const whisperBacklog = (state.queue_size || 0) + (state.running || 0);
  if (state.paused) {
    queueToggleLabel.textContent = whisperBacklog > 0
      ? `Paused — Resume (${whisperBacklog} waiting)`
      : "Paused — Resume";
    queueToggle.classList.add("queue-paused");
  } else {
    queueToggleLabel.textContent = whisperBacklog > 0
      ? `Pause processing (${whisperBacklog} in queue)`
      : "Pause processing";
    queueToggle.classList.remove("queue-paused");
  }
}

// Initial render + initial workers state. After this, /events drives all
// updates — no polling.
refetch();
daemon.workersStatus().then(applyQueueState).catch(() => {});

eventStream.subscribe((event) => {
  if (event.type === "workers") {
    applyQueueState(event.state);
  } else if (event.type === "job") {
    handleJobEvent(event);
  } else if (event.job_id && (event.type === "done" || event.type === "error")) {
    patchJobInPlace(event);
  } else if (event.job_id && event.type === "stage") {
    patchStagePercent(event);
  }
});

/**
 * Transcribing percent tick: update the row's data and its badge only —
 * no list re-render, no refetch. Stage CHANGES still arrive as `job`
 * events (update_status), so anything but "transcribing" just clears the
 * percent here.
 * @param {{job_id: string, stage: string, percent?: number | null}} event
 */
function patchStagePercent(event) {
  const j = allJobs.find((x) => x.id === event.job_id);
  if (!j || j.status !== "running") return;
  const percent = event.stage === "transcribing" ? (event.percent ?? null) : null;
  if (j.progress_stage === "transcribing" || event.stage === "transcribing") {
    if ((j.progress_percent ?? null) === percent && j.progress_stage === event.stage) return;
    if (event.stage === "transcribing") j.progress_stage = "transcribing";
    j.progress_percent = percent;
    const badge = document.querySelector(
      `tr[data-id="${CSS.escape(j.id)}"] .status-badge`,
    );
    if (badge) {
      const { label, cls } = renderStatusBadge(j);
      badge.className = `status-badge status-${cls}`;
      badge.innerHTML = label;
    }
  }
}

/**
 * Insert / update / remove a row based on a job event from the daemon.
 * @param {{action: string, job: JobSummary}} event
 */
function handleJobEvent(event) {
  if (event.action === "deleted") {
    const id = event.job?.id;
    if (id) {
      allJobs = allJobs.filter((j) => j.id !== id);
      render();
    }
    return;
  }
  // created | updated — replace the matching row in place (or prepend).
  const j = event.job;
  if (!j) return;
  const idx = allJobs.findIndex((x) => x.id === j.id);
  if (idx >= 0) {
    allJobs[idx] = { ...allJobs[idx], ...j };
  } else {
    allJobs.unshift(j);
  }
  render();
}

/**
 * Patch local row from a done/error event so the status badge reflects
 * pipeline completion without a fetch. Stage transitions themselves arrive
 * as `job` events; `stage` events only feed patchStagePercent.
 * @param {{type: string, job_id: string, error?: string}} event
 */
function patchJobInPlace(event) {
  const j = allJobs.find((x) => x.id === event.job_id);
  if (!j) return;
  if (event.type === "done") {
    j.status = /** @type {JobStatus} */ ("done");
    j.progress_stage = null;
    j.progress_percent = null;
  } else if (event.type === "error") {
    j.status = /** @type {JobStatus} */ ("failed");
    j.progress_stage = null;
    j.progress_percent = null;
  }
  render();
}

async function refetch() {
  try {
    /** @type {JobStatus[] | undefined} */
    let statuses;
    if (filterStatus.value) {
      statuses = /** @type {JobStatus[]} */ (
        filterStatus.value.split(",").map((s) => s.trim()).filter(Boolean)
      );
    }
    const params = {
      status: statuses,
      kind: filterKind.value || undefined,
      // Empty/whitespace box means "no filtering" — daemon-client.js's
      // listJobs() also trims + drops empty, this is just the same intent
      // expressed at the call site so `undefined` (not `""`) reaches it.
      q: filterSearch?.value.trim() || undefined,
      limit: 500,
    };
    const resp = await daemon.listJobs(params);
    allJobs = resp.items || [];
    lastTotal = typeof resp.total === "number" ? resp.total : allJobs.length;
    render();
  } catch (err) {
    renderError(err);
  }
}

function render() {
  // Prune ids that no longer exist (deleted jobs, or filtered out of the
  // currently fetched set) before recomputing anything selection-related.
  const existingIds = new Set(allJobs.map((j) => j.id));
  for (const id of selectedIds) {
    if (!existingIds.has(id)) selectedIds.delete(id);
  }
  if (allJobs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty">No jobs found.</td></tr>`;
    updateSelectionBar();
    return;
  }
  tbody.innerHTML = allJobs.map(renderRow).join("");
  // Wire up button handlers (event delegation would also work).
  for (const btn of tbody.querySelectorAll("button[data-action]")) {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const id = /** @type {HTMLElement} */ (btn).dataset.id;
      const action = /** @type {HTMLElement} */ (btn).dataset.action;
      if (!id || !action) return;
      handleAction(action, id).catch((err) =>
        alert(`${action} failed: ${stringifyError(err)}`),
      );
    });
  }
  // Row selection checkboxes.
  for (const cb of tbody.querySelectorAll("input.row-select")) {
    cb.addEventListener("click", (ev) => {
      ev.stopPropagation();
      onRowCheckboxClick(/** @type {MouseEvent} */ (ev));
    });
  }
  // Row click → open.
  for (const row of tbody.querySelectorAll("tr[data-id]")) {
    row.addEventListener("click", (ev) => {
      // Ignore clicks that originated on a button, link, checkbox, or label
      // (the leftmost select-column shouldn't open the side panel).
      const target = /** @type {HTMLElement} */ (ev.target);
      if (target.closest("button, a, input, label")) return;
      const id = /** @type {HTMLElement} */ (row).dataset.id;
      if (id) openInSidePanel(id).catch((err) => alert(stringifyError(err)));
    });
  }
  updateSelectionBar();
}

/** @param {JobSummary} j */
function renderRow(j) {
  const kindIcon = j.kind === "youtube" ? "▶" : "📄";
  const created = formatDate(j.created_at);
  // Filesystem convention: show the import date only when it actually says
  // something the Created date doesn't — i.e. never for locally processed
  // jobs, where added_at === created_at.
  const importedLine =
    j.added_at && !isSameCalendarDay(j.created_at, j.added_at)
      ? `<div class="muted small imported-note">imported ${escapeHtml(formatDate(j.added_at))}</div>`
      : "";
  const titleText = j.title || j.url;
  const actions = renderActions(j);
  const titleAttr = escapeHtml(titleText);
  const urlAttr = escapeHtml(j.url);
  const { label, cls } = renderStatusBadge(j);
  const checked = selectedIds.has(j.id) ? "checked" : "";
  const missingBadge = renderMissingSecondsBadge(j);
  return `
    <tr data-id="${escapeHtml(j.id)}">
      <td class="select-col">
        <input type="checkbox" class="row-select" data-id="${escapeHtml(j.id)}" ${checked} />
      </td>
      <td class="kind" title="${j.kind}">${kindIcon}</td>
      <td class="title">
        <div class="title-text">${titleAttr}</div>
        <div class="url muted small" title="${urlAttr}">${urlAttr}</div>
        ${missingBadge}
      </td>
      <td><span class="status-badge status-${cls}">${label}</span></td>
      <td class="muted small">${escapeHtml(created)}${importedLine}</td>
      <td class="actions">${actions}</td>
    </tr>
  `;
}

const STAGE_LABELS = {
  extracting: "Extracting",
  fetching_captions: "Fetching captions",
  downloading: "Downloading",
  transcribing: "Transcribing",
  ready: "Preparing",
  summarizing: "Summarizing",
  paused: "Paused",
  queued: "Queued",
};

/**
 * Pick the human-friendly status badge for a row.
 * For ``status=running`` we surface ``progress_stage`` so users see what the
 * pipeline is actually doing right now (downloading / transcribing /
 * summarizing / paused) instead of the catch-all "running".
 * @param {JobSummary} j
 * @returns {{label: string, cls: string}}
 */
function renderStatusBadge(j) {
  if (j.status === "running" && j.progress_stage) {
    const cls = j.progress_stage === "paused" ? "paused" : "running";
    return {
      label: escapeHtml(withStagePercent(
        STAGE_LABELS[j.progress_stage] || j.progress_stage,
        j.progress_stage === "transcribing" ? j.progress_percent : null,
      )),
      cls,
    };
  }
  return { label: escapeHtml(j.status), cls: escapeHtml(j.status) };
}

/**
 * "~5 min not recognized" badge for a row whose transcript is known to be
 * incomplete — see JobSummary.transcript_missing_seconds (daemon
 * workers/transcribe.py's coverage check). Only shown when the value is
 * present and positive; null/0 (the vast majority of rows, and every job
 * predating this diagnostic) renders nothing.
 * @param {JobSummary} j
 * @returns {string}
 */
function renderMissingSecondsBadge(j) {
  const seconds = j.transcript_missing_seconds;
  if (!seconds || seconds <= 0) return "";
  const text = `${formatApproxDuration(seconds)} not recognized`;
  return `<div class="muted small missing-seconds-badge" title="Whisper couldn't reliably transcribe part of this recording — see the Transcript tab for exactly where.">${escapeHtml(text)}</div>`;
}

/** @param {JobSummary} j */
function renderActions(j) {
  const open = `<button data-action="open" data-id="${escapeHtml(j.id)}">Open</button>`;
  const del = `<button data-action="delete" data-id="${escapeHtml(j.id)}" class="danger">Delete</button>`;
  const retry =
    j.status === "failed"
      ? `<button data-action="retry" data-id="${escapeHtml(j.id)}">Retry</button>`
      : "";
  // Diagnostics are only ever recorded for a Whisper-transcribed job (see
  // storage/migrations.py v10) — showing the button only there avoids an
  // always-present control that just says "nothing recorded" for every
  // page/PDF/YouTube-caption job in the library.
  const diagnostics =
    j.status === "done" && j.transcript_source === "whisper"
      ? `<button data-action="diagnostics" data-id="${escapeHtml(j.id)}">Diagnostics</button>`
      : "";
  return `${open}${retry}${diagnostics}${del}`;
}

/**
 * @param {string} action
 * @param {string} id
 */
async function handleAction(action, id) {
  if (action === "open") {
    await openInSidePanel(id);
  } else if (action === "delete") {
    const job = allJobs.find((x) => x.id === id);
    const what = job?.title || job?.url || id;
    if (!confirm(`Delete "${what}"? This cannot be undone.`)) return;
    await daemon.deleteJob(id);
    allJobs = allJobs.filter((x) => x.id !== id);
    render();
  } else if (action === "retry") {
    const job = allJobs.find((x) => x.id === id);
    if (!job) return;
    if (!confirm(`Re-run "${job.title || job.url}"?`)) return;
    try {
      await daemon.retryJob(id);
      await refetch();
      await openInSidePanel(id);
    } catch (err) {
      alert(`Retry failed: ${stringifyError(err)}`);
    }
  } else if (action === "diagnostics") {
    await downloadJobDiagnostics(id);
  }
}

/**
 * Fetch a job's persisted Whisper diagnostic record and trigger a download
 * of the JSON — the library's equivalent of the options page's "Build
 * diagnostics report" copy/save flow, just scoped to one job and download-
 * only (no separate preview step). Safe to hand to someone else — same
 * privacy posture as the daemon-wide diagnostics report (no cookies, no
 * transcript text — see api/jobs.py's GET /jobs/{id}/diagnostics).
 * @param {string} id
 */
async function downloadJobDiagnostics(id) {
  try {
    const report = await daemon.getJobDiagnostics(id);
    if (!report.available) {
      alert("No diagnostics were recorded for this job.");
      return;
    }
    const blob = new Blob([JSON.stringify(report, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `tldr-diagnostics-${id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  } catch (err) {
    alert(`Failed to fetch diagnostics: ${stringifyError(err)}`);
  }
}

/** @param {string} id */
async function openInSidePanel(id) {
  // Kick off the panel open FIRST, synchronously within the button-click
  // gesture — Firefox's sidebarAction.open() rejects if any await runs
  // before it. The promise is awaited below so the existing
  // toast-on-failure path still works. (The Chrome path inside the shim
  // resolves the current window itself, same as before.)
  const opening = openSidePanel();
  // Target ONLY this Library tab's window — that's where the panel opens.
  // Other windows' panels keep following their own tabs (state is keyed by
  // windowId, see lib/active-job.js).
  const win = await chrome.windows.getCurrent();
  const windowId = win.id;
  if (windowId != null) {
    // A non-empty library search rides along as a one-shot hand-over: the
    // side panel opens the Transcript tab with it prefilled (sidepanel/app.js
    // _receiveSearchHandoff). Written in the same set() as the active job so
    // the panel sees both in one storage.onChanged event.
    const query = filterSearch?.value.trim() || "";
    /** @type {Record<string, unknown>} */
    const update = { [activeJobKey(windowId)]: { jobId: id, url: null } };
    if (query) update[searchHandoffKey(windowId)] = { jobId: id, query };
    await chrome.storage.session.set(update);
    // Try to broadcast so an already-open side panel in this window switches.
    try {
      // shouldSwitch=true: Library "open in side panel" is an explicit
      // request to follow this job — bypass the source-tab guard
      // background.js applies to toolbar-click submissions.
      await chrome.runtime.sendMessage({
        type: "job-created", jobId: id, shouldSwitch: true, windowId,
      });
    } catch {
      // No side panel listening — that's fine, it'll read storage on next open.
    }
  }
  // Best-effort attempt to open the side panel. Requires a user gesture,
  // which the button click satisfies (the call was issued synchronously
  // above; only the await is deferred).
  try {
    await opening;
  } catch (err) {
    // Common case: opening a side panel from a tab page sometimes requires the
    // user gesture to come through the action button. Show a friendly hint.
    console.warn("[TLDR] sidePanel.open from library failed", err);
    showToast("Open the side panel from the toolbar to view this job.");
  }
}

/**
 * @param {string} text  - may contain `\n`; CSS (`white-space: pre-line`)
 *   renders it as a line break, for the multi-part import summary.
 * @param {number} [duration]  - ms before auto-dismiss; default matches the
 *   original single-line 3s toast.
 */
function showToast(text, duration = 3000) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = text;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), duration);
}

/** @param {unknown} err */
function renderError(err) {
  tbody.innerHTML = `<tr><td colspan="6" class="empty error">Failed to load jobs: ${escapeHtml(stringifyError(err))}</td></tr>`;
}

/**
 * Whether two ISO datetime strings fall on the same local calendar day —
 * used to decide whether the Created column needs its "imported …"
 * sub-line at all. Malformed input is treated as "same day" (i.e. suppress
 * the sub-line) so a parse failure never surfaces a bogus date.
 * @param {string} isoA
 * @param {string} isoB
 */
function isSameCalendarDay(isoA, isoB) {
  const a = new Date(isoA);
  const b = new Date(isoB);
  if (Number.isNaN(a.getTime()) || Number.isNaN(b.getTime())) return true;
  return (
    a.getFullYear() === b.getFullYear() &&
    a.getMonth() === b.getMonth() &&
    a.getDate() === b.getDate()
  );
}

/** @param {string} iso */
function formatDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const now = new Date();
  const sameDay =
    d.getFullYear() === now.getFullYear() &&
    d.getMonth() === now.getMonth() &&
    d.getDate() === now.getDate();
  if (sameDay) {
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }
  return d.toLocaleDateString([], { year: "numeric", month: "short", day: "numeric" });
}

