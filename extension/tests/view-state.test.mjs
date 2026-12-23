import { test } from "node:test";
import assert from "node:assert/strict";

import {
  computeAnchor,
  hasExplicitTime,
  initialPlayback,
  isNearEnd,
  PLAYBACK_SAVE_EVERY_MS,
  resolveAnchor,
  resumeDecision,
  stepPlayback,
} from "../src/lib/view-state.js";

const items = [
  { key: "0", top: 100, height: 40 },
  { key: "15", top: 140, height: 80 },
  { key: "42", top: 220, height: 40 },
];

test("computeAnchor: inside an item → key + fraction", () => {
  assert.deepEqual(computeAnchor(items, 180, 1000), { key: "15", offset: 0.5, ratio: 0.18 });
});

test("computeAnchor: above the first item → absolute px; bottom → end", () => {
  assert.equal(computeAnchor(items, 30, 1000).key, "");
  assert.equal(computeAnchor(items, 30, 1000).offset, 30);
  assert.equal(computeAnchor(items, 996, 1000).key, "end");
  // Nothing to scroll: never "end".
  assert.equal(computeAnchor(items, 0, 0).key, "");
});

test("resolveAnchor survives a different width (heights/tops change)", () => {
  const a = computeAnchor(items, 180, 1000);
  const narrow = [
    { key: "0", top: 100, height: 80 },
    { key: "15", top: 180, height: 160 },
    { key: "42", top: 340, height: 80 },
  ];
  assert.equal(resolveAnchor(narrow, a, 2000), 260);
});

test("resolveAnchor: missing item → null, numeric fallback, ratio fallback, clamps", () => {
  const a = { key: "30", offset: 0.5, ratio: 0.5 };
  assert.equal(resolveAnchor([], a, 1000), null);
  assert.equal(resolveAnchor(items, a, 1000, { numericKeys: true }), 180);
  assert.equal(resolveAnchor([], a, 1000, { allowRatio: true }), 500);
  assert.equal(resolveAnchor(items, { key: "end", offset: 0, ratio: 1 }, 700), 700);
  assert.equal(resolveAnchor(items, { key: "", offset: 5000, ratio: 0 }, 700), 700);
  assert.equal(resolveAnchor(items, { key: "42", offset: 0, ratio: 0 }, 100), 100);
});

test("isNearEnd: last 15 s or 97 %", () => {
  assert.equal(isNearEnd(3590, 3600), true);
  assert.equal(isNearEnd(3400, 3600), false);
  assert.equal(isNearEnd(98, 100), true);
  assert.equal(isNearEnd(50, 0), false);
});

const S = (currentTime, extra = {}) => ({ currentTime, duration: 3600, paused: false, matches: true, ...extra });

test("stepPlayback: saves positions, throttled while playing, immediate on pause", () => {
  let st = initialPlayback(null);
  let r = stepPlayback(st, S(120), 1000);
  assert.equal(r.write, 120);
  st = r.state;
  r = stepPlayback(st, S(123), 2000);
  assert.equal(r.write, undefined);
  st = r.state;
  r = stepPlayback(st, S(126), 1000 + PLAYBACK_SAVE_EVERY_MS);
  assert.equal(r.write, 126);
  st = r.state;
  r = stepPlayback(st, S(127, { paused: true }), 1000 + PLAYBACK_SAVE_EVERY_MS + 500);
  assert.equal(r.write, 127);
});

test("stepPlayback: ignores non-matching media (ads) and unknown duration", () => {
  const st = initialPlayback(600);
  assert.equal(stepPlayback(st, S(5, { matches: false }), 10_000).write, undefined);
  assert.equal(stepPlayback(st, S(700, { duration: 0 }), 10_000).write, undefined);
});

test("stepPlayback: a player reset to 0 never erases the saved minute", () => {
  let st = initialPlayback(1500);
  // Paused at 0 forever.
  for (let i = 0; i < 10; i++) {
    const r = stepPlayback(st, S(0, { paused: true }), 10_000 + i * 3000);
    assert.equal(r.write, undefined);
    st = r.state;
  }
  // Repeated snaps to 0 with a little jitter, no real progress.
  for (const t of [0.4, 0, 1.2, 0, 2]) {
    const r = stepPlayback(st, S(t), 50_000);
    assert.equal(r.write, undefined);
    st = r.state;
  }
  assert.equal(st.saved, 1500);
});

test("stepPlayback: really watching from the start clears after progress", () => {
  let st = initialPlayback(1500);
  /** @type {any} */
  let last;
  for (const t of [0, 3, 6, 9]) {
    last = stepPlayback(st, S(t), 10_000 + t * 1000);
    st = last.state;
  }
  assert.equal(last.write, null);
  assert.equal(st.saved, null);
});

test("stepPlayback: seeking backwards to a real minute is saved; end clears", () => {
  let st = initialPlayback(1500);
  let r = stepPlayback(st, S(300, { paused: true }), 10_000);
  assert.equal(r.write, 300);
  st = r.state;
  r = stepPlayback(st, S(3595), 20_000);
  assert.equal(r.write, null);
  assert.equal(stepPlayback(r.state, S(3598), 30_000).write, undefined);
});

test("hasExplicitTime", () => {
  assert.equal(hasExplicitTime("https://www.youtube.com/watch?v=x&t=120s"), true);
  assert.equal(hasExplicitTime("https://example.com/v?start=30"), true);
  assert.equal(hasExplicitTime("https://example.com/v#t=30"), true);
  assert.equal(hasExplicitTime("https://riverside.com/webinar/watch/abc?at=6e4d5f25"), false);
  assert.equal(hasExplicitTime("not a url"), false);
});

test("resumeDecision", () => {
  const fresh = { currentTime: 0.5, duration: 3600, matches: true };
  assert.deepEqual(resumeDecision(fresh, 1500, false), { decided: true, seek: 1500 });
  // Not decidable yet: ad / metadata missing.
  assert.deepEqual(resumeDecision({ ...fresh, matches: false }, 1500, false), { decided: false, seek: null });
  assert.deepEqual(resumeDecision({ ...fresh, duration: 0 }, 1500, false), { decided: false, seek: null });
  assert.deepEqual(resumeDecision(null, 1500, false), { decided: false, seek: null });
  // Decided, no seek.
  assert.deepEqual(resumeDecision(fresh, 1500, true), { decided: true, seek: null });
  assert.deepEqual(resumeDecision(fresh, 8, false), { decided: true, seek: null });
  assert.deepEqual(resumeDecision(fresh, null, false), { decided: true, seek: null });
  assert.deepEqual(resumeDecision({ ...fresh, currentTime: 40 }, 1500, false), { decided: true, seek: null });
  assert.deepEqual(resumeDecision(fresh, 3595, false), { decided: true, seek: null });
});
