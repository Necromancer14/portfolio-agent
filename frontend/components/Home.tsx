import Image from "next/image";
import { useCallback, useState, type ReactNode } from "react";

import { switchMotion } from "../lib/motion";
import { PORTFOLIO_URL, SAMPLE_JOB, STARTERS } from "../lib/site";
import Board from "./Board";
import Count from "./Count";
import { Mark, type MarkName } from "./Marks";
import TypedHint from "./TypedHint";
import Words, { turn } from "./Words";

// `asks` is the line of a job that types itself into the empty box and then lights up this
// proof. Each pair is on the portfolio: the certificate agent runs on Azure AI Foundry, the TELUS
// work processed orders, and Invoice Desk runs on LangGraph.
const PROOF = [
  {
    id: "coi",
    asks: "Azure AI Foundry in production",
    href: `${PORTFOLIO_URL}#case-coi`,
    figure: (
      <>
        <Count from={0} to={95} />%
      </>
    ),
    name: "Certificate of insurance agent",
    what: "of requests covered by its automated scenarios",
  },
  {
    id: "telus",
    asks: "Automate order processing",
    href: `${PORTFOLIO_URL}#work`,
    figure: (
      <>
        15<small> to </small>
        <Count from={15} to={3} />
        <small> min</small>
      </>
    ),
    name: "TELUS Business Connect",
    what: "average handling time per order",
  },
  {
    id: "desk",
    asks: "Hands-on LangGraph",
    href: `${PORTFOLIO_URL}#proof`,
    figure: "0",
    name: "Invoice Desk",
    what: "unsafe approvals on 92 synthetic test invoices",
  },
];
const JOB_LINES = PROOF.map((p) => p.asks);

const KEYS: MarkName[] = ["azure", "langgraph", "python", "claude"];

const MODES = {
  job: { tab: "Paste a job", label: "Paste the job description here", go: "Connect it" },
  question: { tab: "Ask a question", label: "Ask about Maaz's work", go: "Ask" },
} as const;
export type Mode = keyof typeof MODES;

type Props = {
  onAsk: (question: string, isJob: boolean) => void;
  // the text box with its send button; the chat owns the draft
  composer: (options: { label: string; go: string; extra: ReactNode; isJob: boolean }) => ReactNode;
};

export default function Home({ onAsk, composer }: Props) {
  const [mode, setMode] = useState<Mode>("job");
  const [demo, setDemo] = useState(true); // the typed examples, until the box is used
  const [lit, setLit] = useState<number | null>(null);
  const onLine = useCallback((line: number | null) => setLit(line), []);

  function endDemo() {
    setDemo(false);
    setLit(null);
  }

  return (
    <div className="wrap">
      <div className="hero">
        <div className="keys" aria-hidden="true">
          {KEYS.map((name, i) => (
            <span key={name} className="float" data-mark={name} style={turn(i)}>
              <Mark name={name} />
            </span>
          ))}
        </div>
        <h1 className="big">
          <span>
            <Words text="Put your job next to" />
          </span>{" "}
          <em>
            <Words text="the proof" from={5} />
          </em>
        </h1>
        <p className="sub rise" style={turn(5)}>
          Paste a job description. Each requirement gets connected to something Maaz has really
          done, or left open if there&apos;s no evidence.
        </p>
      </div>
      <Board
        className="home"
        wires={PROOF.map((p, i) => ({ from: "sheet", to: p.id, kind: "strong", lit: lit === i }))}
      >
        <div
          className="paper sheet rise"
          style={turn(4)}
          data-from="sheet"
          onFocus={(e) => {
            if (e.target instanceof HTMLTextAreaElement) endDemo();
          }}
        >
          <div className="tabs" role="group" aria-label="What do you have?" data-mode={mode}>
            {(Object.keys(MODES) as Mode[]).map((m) => (
              <button
                key={m}
                type="button"
                aria-pressed={mode === m}
                onClick={() => {
                  setMode(m);
                  setLit(null);
                }}
              >
                {MODES[m].tab}
              </button>
            ))}
          </div>
          <div className="write">
            {demo &&
              (mode === "job" ? (
                <TypedHint key="job" lines={JOB_LINES} onLine={onLine} />
              ) : (
                <TypedHint key="question" lines={STARTERS} />
              ))}
            {composer({
              label: MODES[mode].label,
              go: MODES[mode].go,
              isJob: mode === "job",
              extra: mode === "job" && (
                <button type="button" className="link" onClick={() => onAsk(SAMPLE_JOB, true)}>
                  Try a sample job
                </button>
              ),
            })}
          </div>
        </div>
        <div className="right">
          <div className="me rise" style={turn(5)}>
            <span className="photo">
              <Image
                src="/maaz.webp"
                alt="Maaz Mahmood Fazal"
                width={96}
                height={96}
                priority
                unoptimized
              />
            </span>
            <div>
              <b>Maaz Mahmood Fazal</b>
              <span className="muted">AI Engineer, Riyadh</span>
              <span className="open-to">Open to roles, 15 days&apos; notice</span>
            </div>
          </div>
          {PROOF.map((p, i) => (
            <a
              key={p.id}
              className={`proof tilt port rise${lit === i ? " lit" : ""}`}
              style={turn(i + 6)}
              data-to={p.id}
              href={p.href}
              target="_blank"
              rel="noreferrer"
            >
              <strong>{p.figure}</strong>
              <span>
                <b>{p.name}</b>
                <span>{p.what}</span>
              </span>
            </a>
          ))}
        </div>
      </Board>
      <div className="quick" role="group" aria-label="Quick questions">
        <p className="eyebrow">Quick questions</p>
        <ul>
          {STARTERS.map((q, i) => (
            <li key={q} className="drop" style={turn(i)}>
              <button type="button" className="key" onClick={() => onAsk(q, false)}>
                {q}
              </button>
            </li>
          ))}
        </ul>
      </div>
      <div className="foot muted">
        <p>
          An AI assistant answers from Maaz&apos;s public portfolio and code. If the answer
          isn&apos;t there, it says so.
        </p>
        <button type="button" className="link" onClick={switchMotion}>
          Animations on or off
        </button>
      </div>
    </div>
  );
}
