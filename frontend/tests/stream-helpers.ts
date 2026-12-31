import { serialize } from "../lib/sse";
import type { ChatEvent } from "../lib/types";

const encoder = new TextEncoder();

// A response whose body the test feeds by hand, so it can look at the page between events.
export function controlledResponse() {
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      controller = c;
    },
  });
  return {
    response: new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } }),
    send: (events: ChatEvent[]) => controller.enqueue(encoder.encode(serialize(events))),
    close: () => controller.close(),
    fail: () => controller.error(new DOMException("Aborted", "AbortError")),
  };
}

export const ROUTE: ChatEvent = { event: "route", route: "research", by: "model" };
export const FINAL: ChatEvent = {
  event: "final",
  status: "answered",
  tokens: 132,
  cost_usd: 0,
  ms: 840,
};
