import { test } from "node:test";
import assert from "node:assert/strict";
import { formatStagePercent, isPercentOnlyUpdate, withStagePercent } from "../src/lib/stage-progress.js";

test("formatStagePercent marks an estimate and clamps", () => {
  assert.equal(formatStagePercent(42), "~42%");
  assert.equal(formatStagePercent(0), "~0%");
  assert.equal(formatStagePercent(120), "~99%");
  assert.equal(formatStagePercent(null), "");
  assert.equal(formatStagePercent(undefined), "");
  assert.equal(formatStagePercent(NaN), "");
});

test("withStagePercent appends only when known", () => {
  assert.equal(withStagePercent("Transcribing", 42), "Transcribing ~42%");
  assert.equal(withStagePercent("Transcribing", null), "Transcribing");
});

test("isPercentOnlyUpdate", () => {
  const active = { stage: "transcribing", detail: undefined, status: "active" };
  assert.equal(isPercentOnlyUpdate(active, "transcribing", undefined), true);
  assert.equal(isPercentOnlyUpdate(active, "summarizing", undefined), false);
  assert.equal(isPercentOnlyUpdate({ ...active, status: "done" }, "transcribing", undefined), false);
  assert.equal(isPercentOnlyUpdate(undefined, "transcribing", undefined), false);
  assert.equal(isPercentOnlyUpdate(active, "transcribing", "x"), false);
});
