// Estimated stage percent ("transcribing" only today — see the daemon's
// workers/transcribe_progress.py). Pure helpers, no DOM.

/**
 * "~42%" for a valid percent, "" otherwise. The tilde marks an estimate.
 * @param {number | null | undefined} percent
 * @returns {string}
 */
export function formatStagePercent(percent) {
  if (typeof percent !== "number" || !Number.isFinite(percent)) return "";
  const p = Math.max(0, Math.min(99, Math.floor(percent)));
  return `~${p}%`;
}

/**
 * ``label`` followed by the formatted percent, if any.
 * @param {string} label
 * @param {number | null | undefined} percent
 * @returns {string}
 */
export function withStagePercent(label, percent) {
  const pct = formatStagePercent(percent);
  return pct ? `${label} ${pct}` : label;
}

/**
 * True when a stage event only moves the percent of the phase that is
 * already active (same stage, same detail) — the caller can then update
 * the text alone instead of rebuilding the timeline.
 * @param {{stage: string, detail?: string, status: string} | undefined} active
 * @param {string} stage
 * @param {string | undefined} detail
 * @returns {boolean}
 */
export function isPercentOnlyUpdate(active, stage, detail) {
  return !!active && active.status === "active" && active.stage === stage
    && (detail === undefined || detail === active.detail);
}
