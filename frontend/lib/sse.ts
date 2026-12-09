// A fetch-based SSE reader. POST needs fetch (EventSource only does GET).

import { EVENT_NAMES, type ChatEvent, type EventName } from "./types";

const SEPARATOR = /\r?\n\r?\n/;

/** The wire format of the given events (used by tests and the fake backend). */
export function serialize(events: ChatEvent[]): string {
  return events.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e)}\n\n`).join("");
}

function parseBlock(block: string): ChatEvent | null {
  let name: string | null = null;
  const data: string[] = [];
  for (const line of block.split(/\r?\n/)) {
    if (line === "" || line.startsWith(":")) continue; // blank or comment (keep-alive)
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") name = value;
    else if (field === "data") data.push(value);
  }
  if (data.length === 0) return null;
  const parsed = JSON.parse(data.join("\n")) as { event?: string };
  const eventName = name ?? parsed.event;
  if (!eventName || !EVENT_NAMES.includes(eventName as EventName)) return null; // unknown: skip
  return { ...parsed, event: eventName } as ChatEvent;
}

/** Events from an SSE body, in order. Chunks may split anywhere, even inside a character. */
export async function* readEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<ChatEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      let match = SEPARATOR.exec(buffer);
      while (match) {
        const event = parseBlock(buffer.slice(0, match.index));
        buffer = buffer.slice(match.index + match[0].length);
        if (event) yield event;
        match = SEPARATOR.exec(buffer);
      }
      if (done) break;
    }
    const rest = buffer.trim() ? parseBlock(buffer) : null; // a last event without blank line
    if (rest) yield rest;
  } finally {
    reader.releaseLock();
  }
}

export type ChatRequest = {
  apiUrl: string;
  sessionId: string;
  question: string;
  signal: AbortSignal;
  fetchFn?: typeof fetch;
};

/** POST /chat and stream its events. Throws on a non-200 answer or a network failure. */
export async function* streamChat({
  apiUrl,
  sessionId,
  question,
  signal,
  fetchFn = fetch,
}: ChatRequest): AsyncGenerator<ChatEvent> {
  const response = await fetchFn(`${apiUrl}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, question }),
    signal,
  });
  if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);
  yield* readEvents(response.body);
}
