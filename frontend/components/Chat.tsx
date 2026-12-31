"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
  type ReactNode,
} from "react";

import { applyEvent, hasContent, isJob, newMessage, type Message } from "../lib/chat";
import { CONTACT_URL, SAMPLE_JOB } from "../lib/site";
import { streamChat } from "../lib/sse";
import { SESSION_ERROR_MESSAGE } from "../lib/types";
import Answer from "./Answer";
import Header from "./Header";
import Home from "./Home";
import JobMatch from "./JobMatch";
import Motion from "./Motion";
import Searching from "./Searching";
import Stations from "./Stations";
import TracePanel from "./TracePanel";

// MAX_JOBMATCH_CHARS in backend/app/guards/input.py
export const MAX_INPUT_CHARS = 20_000;
const FOLD_AFTER_CHARS = 400;
export const SLOW_AFTER_MS = 8_000; // most answers take 2 to 5 s
export const GIVE_UP_AFTER_MS = 120_000; // without any event; the backend's own limits are shorter

// A pasted job description is folded, so the result is not pushed off the screen.
function Question({ text }: { text: string }) {
  if (text.length <= FOLD_AFTER_CHARS && text !== SAMPLE_JOB) {
    return <p className="paper slip">{text}</p>;
  }
  return (
    <details className="paper slip">
      <summary>
        {text === SAMPLE_JOB ? "Sample job" : "Pasted text"}, {text.split(/\s+/).length} words
      </summary>
      <div className="pasted">{text}</div>
    </details>
  );
}

function Waiting({ slow, job, onStop }: { slow: boolean; job: boolean; onStop: () => void }) {
  const usual = job
    ? "A long job description can take up to a minute."
    : "Usually a few seconds. If the assistant was asleep, up to a minute.";
  return (
    <div className="waiting">
      <p role="status">
        {slow
          ? "Still working. This one is taking longer than usual, and you don't need to do anything."
          : usual}
      </p>
      <button type="button" className="link" onClick={onStop}>
        Stop
      </button>
    </div>
  );
}

type FailureProps = { message: Message; busy: boolean; onRetry: () => void };

function Failure({ message, busy, onRetry }: FailureProps) {
  return (
    <div role="alert" className="failure">
      <h2>{message.timedOut ? "No answer after two minutes" : "The answer didn't come through"}</h2>
      <p>
        {message.timedOut ? "Something is stuck on our side." : message.error} Your question is still
        here, so you don&apos;t need to retype it.
      </p>
      <div className="actions">
        <button type="button" className="btn go" disabled={busy} onClick={onRetry}>
          Try again
        </button>
        <a className="btn" href={CONTACT_URL} target="_blank" rel="noreferrer">
          Contact Maaz
        </a>
      </div>
    </div>
  );
}

type ComposerOptions = {
  label: string;
  go: string;
  extra?: ReactNode;
  isJob?: boolean;
  docked?: boolean;
};

type Props = { apiUrl?: string; fetchFn?: typeof fetch; children?: ReactNode };

export default function Chat({ apiUrl = process.env.NEXT_PUBLIC_API_URL, fetchFn, children }: Props) {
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
    if (wasBusy.current && !busy) input.current?.focus({ preventScroll: true });
    wasBusy.current = busy;
  }, [busy]);

  const ask = useCallback(
    async (question: string, asJob = false, replaceId?: number) => {
      if (!apiUrl) return;
      sessionId.current ??= crypto.randomUUID();
      const controller = new AbortController();
      abort.current = controller;
      const id = replaceId ?? nextId.current++;
      const update = (change: (m: Message) => Message) => {
        if (controller.signal.aborted) return; // no state updates after unmount
        setMessages((all) => all.map((m) => (m.id === id ? change(m) : m)));
      };
      const fresh = newMessage(id, question, asJob);
      setMessages((all) =>
        replaceId === undefined ? [...all, fresh] : all.map((m) => (m.id === id ? fresh : m)),
      );
      setBusy(true);
      setSlow(false);
      let finished = false;
      const slowTimer = setTimeout(() => setSlow(true), SLOW_AFTER_MS);
      const request = new AbortController(); // aborted by leaving the page or by a silent backend
      const leave = () => request.abort();
      let timedOut = false;
      const giveUp = () => {
        timedOut = true;
        leave();
      };
      controller.signal.addEventListener("abort", leave);
      let quietTimer = setTimeout(giveUp, GIVE_UP_AFTER_MS);
      try {
        for await (const event of streamChat({
          apiUrl,
          sessionId: sessionId.current,
          question,
          signal: request.signal,
          fetchFn,
        })) {
          clearTimeout(quietTimer);
          quietTimer = setTimeout(giveUp, GIVE_UP_AFTER_MS);
          if (event.event === "final" || event.event === "error") finished = true;
          update((m) => applyEvent(m, event));
        }
        if (!finished) update((m) => ({ ...m, error: SESSION_ERROR_MESSAGE, done: true }));
      } catch {
        if (controller.signal.aborted) return;
        update((m) => ({ ...m, error: SESSION_ERROR_MESSAGE, timedOut, done: true }));
      } finally {
        clearTimeout(slowTimer);
        clearTimeout(quietTimer);
        controller.signal.removeEventListener("abort", leave);
        if (!controller.signal.aborted) setBusy(false);
      }
    },
    [apiUrl, fetchFn],
  );

  // a new question starts at the top of the screen, under the header
  const list = useRef<HTMLOListElement>(null);
  const lastId = messages.at(-1)?.id;
  useEffect(() => {
    if (lastId !== undefined) list.current?.lastElementChild?.scrollIntoView?.({ block: "start" });
  }, [lastId]);

  function stop(message: Message) {
    abort.current?.abort();
    setBusy(false);
    setMessages((all) => all.filter((m) => m.id !== message.id));
    setDraft(message.question); // nothing to retype
  }

  function goHome() {
    abort.current?.abort();
    setBusy(false);
    setMessages([]);
    setDraft("");
    window.scrollTo?.({ top: 0 });
  }

  const question = draft.trim();
  const tooLong = question.length > MAX_INPUT_CHARS;

  function composer({ label, go, extra, isJob: asJob = false, docked = false }: ComposerOptions) {
    function send() {
      if (!question || tooLong || busy) return;
      setDraft("");
      void ask(question, asJob);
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
      <form onSubmit={submit} className="composer">
        <label htmlFor="ask-input">{label}</label>
        <textarea
          id="ask-input"
          ref={input}
          rows={docked ? 1 : 5}
          value={draft}
          disabled={busy}
          autoComplete="off"
          enterKeyHint="send"
          placeholder={docked ? "Ask, or paste a job description" : " "}
          aria-invalid={tooLong}
          aria-describedby={tooLong ? "ask-limit" : undefined}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKeyDown}
        />
        {tooLong && (
          <p id="ask-limit" role="status" className="limit">
            {question.length.toLocaleString("en-US")} of {MAX_INPUT_CHARS.toLocaleString("en-US")}{" "}
            characters. Please shorten it: the requirements and responsibilities are enough.
          </p>
        )}
        <div className="composer-foot">
          {extra}
          <button type="submit" className="btn go" disabled={busy || question === "" || tooLong}>
            {go}
          </button>
        </div>
      </form>
    );
  }

  return (
    <div className="shell">
      <Motion />
      <Header onHome={goHome} />
      {children}
      <main>
        {messages.length === 0 ? (
          <Home onAsk={(q, asJob) => void ask(q, asJob)} composer={composer} />
        ) : (
          <ol className="messages wrap" ref={list}>
            {messages.map((m) => (
              <li key={m.id} className="message">
                <Question text={m.question} />
                {/* always there, so a screen reader notices when it changes */}
                <p role="status" className="sr-only">
                  {m.done && !m.error && "The answer is ready."}
                </p>
                {!hasContent(m) && (!m.done || m.error) && (
                  <Stations message={m} isJob={isJob(m)} />
                )}
                {!m.done && !hasContent(m) && (
                  <>
                    <Waiting slow={slow} job={isJob(m)} onStop={() => stop(m)} />
                    <Searching />
                  </>
                )}
                {m.jobMatch ? (
                  <JobMatch match={m.jobMatch} citations={m.citations} busy={!m.done} />
                ) : (
                  m.answer !== "" && <Answer message={m} />
                )}
                {m.error && (
                  <Failure
                    message={m}
                    busy={busy}
                    onRetry={() => void ask(m.question, m.asJob, m.id)}
                  />
                )}
                {(m.done || hasContent(m)) && <TracePanel message={m} />}
                {m.jobMatch && m.done && (
                  <div className="actions">
                    <a className="btn go" href={CONTACT_URL} target="_blank" rel="noreferrer">
                      Contact Maaz
                    </a>
                    <button type="button" className="btn" onClick={goHome}>
                      Check another job
                    </button>
                  </div>
                )}
              </li>
            ))}
          </ol>
        )}
      </main>
      {messages.length > 0 && (
        <div className="dock">
          <div className="wrap">
            {composer({
              label: "Ask another question, or paste a job description",
              go: "Ask",
              docked: true,
            })}
          </div>
        </div>
      )}
    </div>
  );
}
