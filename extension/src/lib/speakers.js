// Speaker helpers for the transcript view (pure, no DOM).

/** Number of distinct heading colours (see .tx-speaker--cN in style.css). */
export const SPEAKER_COLOURS = 8;

/**
 * Display label: the user's name, else "Speaker N" (N = id + 1).
 * @param {number} id
 * @param {import("./api-types.js").Speaker[] | null | undefined} speakers
 * @returns {string}
 */
export function speakerLabel(id, speakers) {
  const name = speakers?.find((s) => s.id === id)?.name?.trim();
  return name || `Speaker ${id + 1}`;
}

/**
 * Speaker talking at ``sec`` (last turn starting at or before it, if it
 * is still running), or null. ``turns`` must be sorted by start_seconds.
 * @param {import("./api-types.js").SpeakerTurn[]} turns
 * @param {number} sec
 * @returns {number | null}
 */
export function speakerAt(turns, sec) {
  let lo = 0;
  let hi = turns.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (turns[mid].start_seconds <= sec) {
      found = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (found < 0) return null;
  const t = turns[found];
  return sec <= t.end_seconds ? t.speaker : null;
}

/**
 * Sorted copy of the job's turns, or [] when there are no speakers.
 * @param {{ speakers?: import("./api-types.js").Speaker[], speaker_turns?: import("./api-types.js").SpeakerTurn[] } | null | undefined} job
 */
export function sortedTurns(job) {
  if (!job?.speakers?.length || !job.speaker_turns?.length) return [];
  return [...job.speaker_turns].sort((a, b) => a.start_seconds - b.start_seconds);
}

const MARKER_RE = /^\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]/;

/**
 * Seconds of a leading [MM:SS] / [HH:MM:SS] marker, or null.
 * @param {string} line
 * @returns {number | null}
 */
export function markerSeconds(line) {
  const m = MARKER_RE.exec(line.trim());
  if (!m) return null;
  return (m[1] ? Number(m[1]) : 0) * 3600 + Number(m[2]) * 60 + Number(m[3]);
}

/**
 * Transcript text with a "Name:" line before each speaker change.
 * Returns ``text`` unchanged when the job has no speakers.
 * @param {string} text
 * @param {Parameters<typeof sortedTurns>[0]} job
 * @returns {string}
 */
export function textWithSpeakers(text, job) {
  const turns = sortedTurns(job);
  if (!turns.length) return text;
  /** @type {number | null} */
  let last = null;
  const out = [];
  for (const line of text.split(/\r?\n/)) {
    const sec = markerSeconds(line);
    const spk = sec === null ? null : speakerAt(turns, sec);
    if (spk !== null && spk !== last) {
      if (out.length && out[out.length - 1].trim()) out.push("");
      out.push(`${speakerLabel(spk, job?.speakers)}:`);
      last = spk;
    }
    out.push(line);
  }
  return out.join("\n");
}
