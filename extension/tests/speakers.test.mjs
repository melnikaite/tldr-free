import { test } from "node:test";
import assert from "node:assert/strict";
import { speakerAt, speakerLabel, textWithSpeakers } from "../src/lib/speakers.js";

const turns = [
  { start_seconds: 0, end_seconds: 10, speaker: 0 },
  { start_seconds: 10, end_seconds: 20, speaker: 1 },
  { start_seconds: 30, end_seconds: 40, speaker: 0 },
];

test("speakerAt finds the running turn", () => {
  assert.equal(speakerAt(turns, 0), 0);
  assert.equal(speakerAt(turns, 10), 1);
  assert.equal(speakerAt(turns, 25), null);
  assert.equal(speakerAt(turns, 35), 0);
  assert.equal(speakerAt([], 5), null);
});

test("speakerLabel falls back to Speaker N", () => {
  const sp = [{ id: 0, name: "Alice", talk_seconds: 1 }, { id: 1, name: "  ", talk_seconds: 1 }];
  assert.equal(speakerLabel(0, sp), "Alice");
  assert.equal(speakerLabel(1, sp), "Speaker 2");
  assert.equal(speakerLabel(2, undefined), "Speaker 3");
});

test("textWithSpeakers adds headings on change only", () => {
  const text = "[00:00] a\n[00:05] b\n[00:12] c\n[00:25] d\n[00:31] e";
  const job = { speakers: [{ id: 0, name: "Ann", talk_seconds: 1 }, { id: 1, name: null, talk_seconds: 1 }], speaker_turns: turns };
  assert.equal(
    textWithSpeakers(text, job),
    "Ann:\n[00:00] a\n[00:05] b\n\nSpeaker 2:\n[00:12] c\n[00:25] d\n\nAnn:\n[00:31] e",
  );
  assert.equal(textWithSpeakers(text, { speakers: [], speaker_turns: turns }), text);
  assert.equal(textWithSpeakers(text, {}), text);
});
