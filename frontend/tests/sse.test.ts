import { expect, test } from "vitest";

import { readEvents, serialize } from "../lib/sse";
import type { ChatEvent } from "../lib/types";

const EVENTS: ChatEvent[] = [
  { event: "route", route: "research", by: "rule" },
  { event: "step", name: "retrieve", status: "done", ms: 12, detail: "3 chunk(s)" },
  { event: "token", text: "Café — naïve 🚀 " },
  { event: "token", text: "line one\nline two" },
  { event: "citations", citations: [{ n: 1, title: "A > B", url: "https://x.test/#b" }], claims: [] },
  { event: "final", status: "answered", tokens: 132, cost_usd: 0, ms: 840 },
];

function streamOf(chunks: Uint8Array[]): ReadableStream<Uint8Array> {
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    },
  });
}

async function collect(stream: ReadableStream<Uint8Array>): Promise<ChatEvent[]> {
  const out: ChatEvent[] = [];
  for await (const event of readEvents(stream)) out.push(event);
  return out;
}

const bytes = new TextEncoder().encode(serialize(EVENTS));

// T8.1: SSE parser on a recorded stream split mid-event: all events parsed in order.
test("T8.1 parses a recorded stream split at every byte offset", async () => {
  for (let cut = 1; cut < bytes.length; cut++) {
    // a cut can fall inside a multi-byte character, in a field name or between \n\n
    const parsed = await collect(streamOf([bytes.slice(0, cut), bytes.slice(cut)]));
    expect(parsed).toEqual(EVENTS);
  }
});

test("T8.1 parses a stream delivered one byte at a time", async () => {
  const single = Array.from(bytes, (b) => Uint8Array.of(b));
  expect(await collect(streamOf(single))).toEqual(EVENTS);
});

test("T8.1 accepts CRLF line endings", async () => {
  const crlf = new TextEncoder().encode(serialize(EVENTS).replaceAll("\n", "\r\n"));
  const halves = [crlf.slice(0, 40), crlf.slice(40)];
  expect(await collect(streamOf(halves))).toEqual(EVENTS);
});

test("T8.1 ignores comments and events it does not know", async () => {
  const text =
    ": keep-alive\n\n" +
    'event: future\ndata: {"event":"future"}\n\n' +
    serialize([EVENTS[0]]);
  expect(await collect(streamOf([new TextEncoder().encode(text)]))).toEqual([EVENTS[0]]);
});

test("T8.1 rejects a data line that is not JSON", async () => {
  const text = "event: token\ndata: {not json\n\n";
  await expect(collect(streamOf([new TextEncoder().encode(text)]))).rejects.toThrow();
});
