// SSE parsing in daemon-client.js: heartbeat comments are ignored, the live
// re-attach endpoint is a GET, and HTTP errors carry `status`.
import test from "node:test";
import assert from "node:assert/strict";

globalThis.chrome = { storage: { local: { get: async () => ({}) } } };
const { daemon } = await import("../src/lib/daemon-client.js");

function mockFetch(status, chunks) {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init });
    const enc = new TextEncoder();
    const body = new ReadableStream({
      start(c) { for (const ch of chunks) c.enqueue(enc.encode(ch)); c.close(); },
    });
    return new Response(status === 200 ? body : chunks.join(""), { status });
  };
  return calls;
}

test("ignores `: ping` comment frames and yields data frames", async () => {
  const calls = mockFetch(200, [
    ": ping\n\n",
    'data: {"type":"delta","delta":"hel"}\n\n: ping\n\n',
    'data: {"type":"done","content":"hello","message_id":3}\n\n',
  ]);
  const out = [];
  for await (const ev of daemon.aiQaLive("job 1")) out.push(ev);
  assert.deepEqual(out.map((e) => e.type), ["delta", "done"]);
  assert.equal(calls[0].init.method, "GET");
  assert.match(calls[0].url, /\/ai\/qa\/job%201\/live$/);
});

test("POST /ai/qa errors expose the HTTP status (409 = turn in flight)", async () => {
  const calls = mockFetch(409, ['{"detail":"already being answered"}']);
  await assert.rejects(
    async () => { for await (const _ of daemon.aiQa({ job_id: "j", question: "q" })) { /* none */ } },
    (err) => err.status === 409,
  );
  assert.equal(calls[0].init.method, "POST");
});
