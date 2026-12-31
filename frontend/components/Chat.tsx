"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";

import { applyEvent, newMessage, type Message } from "../lib/chat";
import { streamChat } from "../lib/sse";
import { SESSION_ERROR_MESSAGE } from "../lib/types";
import JobMatchTable from "./JobMatchTable";
import TracePanel from "./TracePanel";

// One starter question per specialist that works. github, invoice and contact are still stubs in
// backend/app/agents.yaml ("coming soon"): add their starter back when their module lands.
export const STARTERS = [
  "What did Maaz build at TELUS?",
  "Does Maaz fit a role requiring Python, LangGraph and 3+ years?",
];

// MAX_JOBMATCH_CHARS in backend/app/guards/input.py
export const MAX_INPUT_CHARS = 20_000;
const FOLD_AFTER_CHARS = 400;
export const SLOW_AFTER_MS = 8_000; // most answers take 2 to 5 s
export const GIVE_UP_AFTER_MS = 120_000; // without any event; the backend's own limits are shorter

// A pasted job description is folded, so the result is not pushed off the screen.
function Question({ text }: { text: string }) {
  if (text.length <= FOLD_AFTER_CHARS) return <p className="question">{text}</p>;
  return (
    <details className="question">
      <summary>Pasted text, {text.split(/\s+/).length} words</summary>
      <div className="pasted">{text}</div>
    </details>
  );
}

type Props = { apiUrl?: string; fetchFn?: typeof fetch };

export default function Chat({ apiUrl = process.env.NEXT_PUBLIC_API_URL, fetchFn }: Props) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [busy, setBusy] = useState(false);
  const [slow, setSlow] = useState(false);
  const [draft, setDraft] = useState("");
  const sessionId = useRef<string | null>(null); // in memory only: a reload is a new session
  const nextId = useRef(1);
  const abort = useRef<AbortController | null>(null);
  const input = useRef<HTMLTextAreaElement>(null);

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
      setSlow(false);
      let finished = false;
      const slowTimer = setTimeout(() => setSlow(true), SLOW_AFTER_MS);
      const request = new AbortController(); // aborted by leaving the page or by a silent backend
      const leave = () => request.abort();
      controller.signal.addEventListener("abort", leave);
      let quietTimer = setTimeout(leave, GIVE_UP_AFTER_MS);
      try {
        for await (const event of streamChat({
          apiUrl,
          sessionId: sessionId.current,
          question,
          signal: request.signal,
          fetchFn,
        })) {
          clearTimeout(quietTimer);
          quietTimer = setTimeout(leave, GIVE_UP_AFTER_MS);
          if (event.event === "final" || event.event === "error") finished = true;
          update((m) => applyEvent(m, event));
        }
        if (!finished) update((m) => ({ ...m, error: SESSION_ERROR_MESSAGE, done: true }));
      } catch {
        if (controller.signal.aborted) return;
        update((m) => ({ ...m, error: SESSION_ERROR_MESSAGE, done: true }));
      } finally {
        clearTimeout(slowTimer);
        clearTimeout(quietTimer);
        controller.signal.removeEventListener("abort", leave);
        if (!controller.signal.aborted) setBusy(false);
      }
    },
    [apiUrl, fetchFn],
  );

  const question = draft.trim();
  const tooLong = question.length > MAX_INPUT_CHARS;

  function send() {
    if (!question || tooLong || busy) return;
    setDraft("");
    void ask(question);
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    send();
  }

  function onKeyDown(event: KeyboardEvent) {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    event.preventDefault();
    send();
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
            <Question text={m.question} />
            <div className="answer" data-testid="answer" aria-live="polite" aria-busy={!m.done}>
              {m.jobMatch ? m.jobMatch.summary : m.answer}
            </div>
            {slow && !m.done && (
              <p role="status" className="slow">
                Still working. This can take up to a minute.
              </p>
            )}
            {m.jobMatch && <JobMatchTable match={m.jobMatch} citations={m.citations} />}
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
        <label htmlFor="ask-input">Ask about Maaz&apos;s work, or paste a job description</label>
        <textarea
          id="ask-input"
          ref={input}
          rows={2}
          value={draft}
          disabled={busy}
          autoComplete="off"
          enterKeyHint="send"
          aria-invalid={tooLong}
          aria-describedby={tooLong ? "ask-limit" : undefined}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKeyDown}
        />
        <button type="submit" disabled={busy || question === "" || tooLong}>
          Ask
        </button>
        {tooLong && (
          <p id="ask-limit" role="status" className="limit">
            {question.length.toLocaleString("en-US")} of {MAX_INPUT_CHARS.toLocaleString("en-US")}{" "}
            characters. Please shorten it: the requirements and responsibilities are enough.
          </p>
        )}
      </form>
    </section>
  );
}
