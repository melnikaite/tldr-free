// Pure logic behind the side panel's "land where the reader left it"
// restoration (sidepanel/resume.js does the DOM / chrome.* glue; the state
// itself lives in the daemon, see JobViewState in api-types.js).
//
// Three independent pieces, all side-effect free so they are unit-tested
// (tests/view-state.test.mjs):
//
//   - scroll anchors: a width-independent description of the scroll
//     position (which element the viewport top sits in + how far into it),
//     so a narrower panel or late-loading content still lands on the same
//     text;
//   - playback tracking: which media positions are worth saving, and which
//     are a broken player resetting to 0:00 that must NOT erase the saved
//     minute;
//   - resume decision: whether freshly loaded media should be seeked to the
//     saved position once.

/** Below this many seconds a saved position isn't worth resuming to. */
export const MIN_RESUME_SECONDS = 10;
/** Media at/under this position counts as "fresh, not started yet". */
export const FRESH_MEDIA_SECONDS = 3;
/** Seconds of continuous playback from near the start that prove the
 *  reader really is watching from the start (vs. a player reset). */
export const RESET_CONFIRM_SECONDS = 8;
/** Saved-position writes while playing are at most this frequent. */
export const PLAYBACK_SAVE_EVERY_MS = 5000;
/** Finished = within this many seconds of the end … */
export const END_TAIL_SECONDS = 15;
/** … or past this fraction of the duration. */
export const END_RATIO = 0.97;
/** Within this many px of the bottom counts as "at the end". */
export const AT_END_PX = 8;

// ---------------------------------------------------------------------------
// Scroll anchors
// ---------------------------------------------------------------------------

/**
 * @typedef {object} AnchorItem
 * @property {string} key      stable identity (segment second, block index)
 * @property {number} top      document-relative top, px
 * @property {number} height   px
 */

/**
 * @typedef {object} ScrollAnchor
 * @property {string} key      item key; "" = above the first item (offset is
 *   then absolute px), "end" = scrolled to the very bottom
 * @property {number} offset   fraction (0..1) of the item's height the
 *   viewport top is below the item's top; absolute px when key === ""
 * @property {number} ratio    scrollTop / scrollMax — fallback, 0..1
 */

/** @param {number} v @param {number} lo @param {number} hi */
function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}

/**
 * Describe ``scrollTop`` relative to ``items`` (document order).
 *
 * @param {AnchorItem[]} items
 * @param {number} scrollTop
 * @param {number} scrollMax  scrollHeight - viewport height (>= 0)
 * @returns {ScrollAnchor}
 */
export function computeAnchor(items, scrollTop, scrollMax) {
  const ratio = scrollMax > 0 ? clamp(scrollTop / scrollMax, 0, 1) : 0;
  const round = (/** @type {number} */ n) => Math.round(n * 1000) / 1000;
  if (scrollMax > 0 && scrollMax - scrollTop <= AT_END_PX && scrollTop > 0) {
    return { key: "end", offset: 0, ratio: 1 };
  }
  if (!items.length || scrollTop < items[0].top) {
    return { key: "", offset: Math.max(0, Math.round(scrollTop)), ratio: round(ratio) };
  }
  // Last item whose top is at/above the viewport top.
  let lo = 0;
  let hi = items.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (items[mid].top <= scrollTop) lo = mid;
    else hi = mid - 1;
  }
  const it = items[lo];
  const offset = it.height > 0 ? clamp((scrollTop - it.top) / it.height, 0, 1) : 0;
  return { key: it.key, offset: round(offset), ratio: round(ratio) };
}

/**
 * Where to scroll to restore ``anchor`` in the current layout. With
 * ``numericKeys`` (transcript: key = segment second) a missing key falls
 * back to the closest earlier item. Returns null when the anchor's item
 * isn't rendered (yet) and no fallback applies — the caller may retry.
 *
 * @param {AnchorItem[]} items
 * @param {ScrollAnchor} anchor
 * @param {number} scrollMax
 * @param {{ numericKeys?: boolean, allowRatio?: boolean }} [opts]
 * @returns {number | null}
 */
export function resolveAnchor(items, anchor, scrollMax, opts = {}) {
  const max = Math.max(0, scrollMax);
  if (anchor.key === "end") return max;
  if (anchor.key === "") return clamp(anchor.offset, 0, max);
  let it = items.find((i) => i.key === anchor.key);
  if (!it && opts.numericKeys) {
    const want = Number(anchor.key);
    if (Number.isFinite(want)) {
      for (const i of items) {
        const k = Number(i.key);
        if (!Number.isFinite(k)) continue;
        if (k <= want) it = i;
        else break;
      }
    }
  }
  if (it) return clamp(it.top + clamp(anchor.offset, 0, 1) * it.height, 0, max);
  if (opts.allowRatio) return clamp(anchor.ratio, 0, 1) * max;
  return null;
}

// ---------------------------------------------------------------------------
// Playback position
// ---------------------------------------------------------------------------

/** @param {number} t @param {number} duration */
export function isNearEnd(t, duration) {
  if (!(duration > 0)) return false;
  return t >= duration - END_TAIL_SECONDS || t >= duration * END_RATIO;
}

/**
 * @typedef {object} PlaybackState
 * @property {number | null} saved      what the daemon holds (as far as we know)
 * @property {number} writtenAt         ms timestamp of our last write (0 = none)
 * @property {{ start: number, last: number } | null} low
 *   a run of samples below MIN_RESUME_SECONDS being watched for real progress
 */

/**
 * @typedef {object} PlaybackSample
 * @property {number} currentTime
 * @property {number} duration
 * @property {boolean} paused
 * @property {boolean} matches   duration matches the job (not an ad / other video)
 */

/** @param {number | null | undefined} saved @returns {PlaybackState} */
export function initialPlayback(saved) {
  return {
    saved: typeof saved === "number" && Number.isFinite(saved) ? saved : null,
    writtenAt: 0,
    low: null,
  };
}

/**
 * Feed one media sample; returns the next state and what to write:
 * ``undefined`` = nothing, a number = save that position, ``null`` = clear.
 *
 * Rules:
 * - only the job's own media (``matches``) counts;
 * - near the end → finished → clear;
 * - positions >= MIN_RESUME_SECONDS are saved (every PLAYBACK_SAVE_EVERY_MS
 *   while playing, immediately while paused);
 * - below MIN_RESUME_SECONDS nothing is overwritten until the media has
 *   actually PLAYED RESET_CONFIRM_SECONDS continuously from there — a broken
 *   player that snaps back to 0:00 (paused or not progressing) never erases
 *   the saved minute; a reader really re-watching from the start clears it.
 *
 * @param {PlaybackState} state
 * @param {PlaybackSample} sample
 * @param {number} now  ms
 * @returns {{ state: PlaybackState, write: number | null | undefined }}
 */
export function stepPlayback(state, sample, now) {
  const t = sample.currentTime;
  const d = sample.duration;
  if (!sample.matches || !(d > 0) || !Number.isFinite(t) || t < 0) {
    return { state, write: undefined };
  }
  /** @type {number | null | undefined} */
  let value;
  let low = state.low;
  if (isNearEnd(t, d)) {
    value = null;
    low = null;
  } else if (t < MIN_RESUME_SECONDS) {
    // Continuous forward progress extends the run; anything else restarts it.
    if (!low || t < low.last - 0.5 || t > low.last + 15) low = { start: t, last: t };
    else low = { start: low.start, last: t };
    value = low.last - low.start >= RESET_CONFIRM_SECONDS ? null : undefined;
  } else {
    value = Math.round(t * 10) / 10;
    low = null;
  }
  const next = { ...state, low };
  if (value === undefined) return { state: next, write: undefined };
  if (value === null) {
    if (state.saved === null) return { state: next, write: undefined };
    return { state: { ...next, saved: null, writtenAt: now }, write: null };
  }
  if (state.saved !== null && Math.abs(value - state.saved) < 1) {
    return { state: next, write: undefined };
  }
  if (!sample.paused && state.saved !== null && now - state.writtenAt < PLAYBACK_SAVE_EVERY_MS) {
    return { state: next, write: undefined };
  }
  return { state: { ...next, saved: value, writtenAt: now }, write: value };
}

// ---------------------------------------------------------------------------
// Resume
// ---------------------------------------------------------------------------

/**
 * Whether a page URL pins an explicit start time (then the page decides,
 * we never seek): ``t=`` / ``start=`` / ``time_continue=`` query params or
 * a ``#t=`` / media-fragment hash.
 *
 * @param {string | null | undefined} url
 */
export function hasExplicitTime(url) {
  if (!url) return false;
  try {
    const u = new URL(url);
    for (const p of ["t", "start", "time_continue"]) {
      if (u.searchParams.has(p)) return true;
    }
    return /(?:^#|[#&])t=/.test(u.hash);
  } catch {
    return false;
  }
}

/**
 * Decide whether freshly seen media should be seeked to the saved position.
 *
 * ``decided`` false = not decidable yet (metadata not loaded, an ad or other
 * non-matching media showing) — ask again on the next sample. Once decided
 * (true) the caller remembers it per media element and never asks again for
 * that element, so a reader who seeks back to the start isn't yanked
 * forward a second time, and a player already past FRESH_MEDIA_SECONDS
 * (still playing from before, or a site/YouTube that resumed by itself) is
 * left alone.
 *
 * @param {{ currentTime: number, duration: number, matches: boolean } | null} info
 * @param {number | null | undefined} saved
 * @param {boolean} urlHasTime
 * @returns {{ decided: boolean, seek: number | null }}
 */
export function resumeDecision(info, saved, urlHasTime) {
  if (!info || !info.matches || !(info.duration > 0)) return { decided: false, seek: null };
  if (urlHasTime) return { decided: true, seek: null };
  if (typeof saved !== "number" || !(saved > MIN_RESUME_SECONDS)) return { decided: true, seek: null };
  if (!(info.currentTime < FRESH_MEDIA_SECONDS)) return { decided: true, seek: null };
  if (saved >= info.duration || isNearEnd(saved, info.duration)) return { decided: true, seek: null };
  return { decided: true, seek: saved };
}
