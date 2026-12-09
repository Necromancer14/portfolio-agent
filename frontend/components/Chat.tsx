"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";

import { applyEvent, newMessage, type Message } from "../lib/chat";
import { streamChat } from "../lib/sse";
import { SESSION_ERROR_MESSAGE } from "../lib/types";
import TracePanel from "./TracePanel";

// One starter question per specialist.
export const STARTERS = [
  "What did Maaz build at TELUS?",
  "Does Maaz fit a role requiring Python, LangGraph and 3+ years?",
  "Show me Maaz's GitHub repositories",
  "Can I try a sample invoice?",
  "Can I book a call with Maaz?",
];

type Props = { apiUrl?: string; fetchFn?: typeof fetch };

export default function Chat({ apiUrl = process.env.NEXT_PUBLIC_API_URL, fetchFn }: Props) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [busy, setBusy] = useState(false);
  const [draft, setDraft] = useState("");
  const sessionId = useRef<string | null>(null); // in memory only: a reload is a new session
  const nextId = useRef(1);
  const abort = useRef<AbortController | null>(null);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => () => abort.current?.abort(), []); // leaving the page cancels the request

  // focus returns to the input when an answer (or an error) is complete
  const wasBusy = useRef(false);
  useEffect(() => {
    if (wasBusy.current && !busy) input.current?.focus();
    wasBusy.current = busy;
  }, [busy]);

  const ask = useCallback(
    async (question: string, replaceId?: number) => {
      if (!apiUrl) return;
      sessionId.current ??= crypto.randomUUID();
      const controller = new AbortController();
      abort.current = controller;
      const id = replaceId ?? nextId.current++;
      const update = (change: (m: Message) => Message) => {
        if (controller.signal.aborted) return; // no state updates after unmount
        setMessages((all) => all.map((m) => (m.id === id ? change(m) : m)));
      };
      const fresh = newMessage(id, question);
      setMessages((all) =>
        replaceId === undefined ? [...all, fresh] : all.map((m) => (m.id === id ? fresh : m)),
      );
      setBusy(true);
      let finished = false;
      try {
        for await (const event of streamChat({
          apiUrl,
          sessionId: sessionId.current,
          question,
          signal: controller.signal,
          fetchFn,
        })) {
          if (event.event === "final" || event.event === "error") finished = true;
          update((m) => applyEvent(m, event));
        }
        if (!finished) update((m) => ({ ...m, error: SESSION_ERROR_MESSAGE, done: true }));
      } catch {
        if (controller.signal.aborted) return;
        update((m) => ({ ...m, error: SESSION_ERROR_MESSAGE, done: true }));
      } finally {
        if (!controller.signal.aborted) setBusy(false);
      }
    },
    [apiUrl, fetchFn],
  );

  function submit(event: FormEvent) {
    event.preventDefault();
    const question = draft.trim();
    if (!question || busy) return;
    setDraft("");
    void ask(question);
  }

  return (
    <section className="chat">
      {messages.length === 0 && (
        <div role="group" aria-label="Try asking" className="starters">
          {STARTERS.map((q) => (
            <button key={q} type="button" disabled={busy} onClick={() => void ask(q)}>
              {q}
            </button>
          ))}
        </div>
      )}
      <ol className="messages">
        {messages.map((m, i) => (
          <li key={m.id} className="message">
            <p className="question">{m.question}</p>
            <div className="answer" data-testid="answer" aria-live="polite" aria-busy={!m.done}>
              {m.answer}
            </div>
            {m.error && (
              <div role="alert" className="error">
                <p>{m.error}</p>
                <button type="button" disabled={busy} onClick={() => void ask(m.question, m.id)}>
                  Retry
                </button>
              </div>
            )}
            {m.citations.length > 0 && (
              <ol className="citations" aria-label="Sources">
                {m.citations.map((c) => (
                  <li key={c.n}>
                    <a href={c.url} target="_blank" rel="noreferrer">
                      [{c.n}] {c.title}
                    </a>
                  </li>
                ))}
              </ol>
            )}
            <TracePanel message={m} defaultOpen={i === 0} />
          </li>
        ))}
      </ol>
      <form onSubmit={submit} className="composer">
        <label htmlFor="ask-input">Ask about Maaz&apos;s work</label>
        <input
          id="ask-input"
          ref={input}
          value={draft}
          disabled={busy}
          autoComplete="off"
          onChange={(e) => setDraft(e.target.value)}
        />
        <button type="submit" disabled={busy || draft.trim() === ""}>
          Ask
        </button>
      </form>
    </section>
  );
}
