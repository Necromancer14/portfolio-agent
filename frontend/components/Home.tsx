import Image from "next/image";
import { useState, type ReactNode } from "react";

import { PORTFOLIO_URL, SAMPLE_JOB, STARTERS } from "../lib/site";
import Board from "./Board";

const PROOF = [
  {
    id: "coi",
    href: `${PORTFOLIO_URL}#case-coi`,
    figure: "95%",
    name: "Certificate of insurance agent",
    what: "of requests covered by its automated scenarios",
  },
  {
    id: "telus",
    href: `${PORTFOLIO_URL}#work`,
    figure: (
      <>
        15<small> to </small>3<small> min</small>
      </>
    ),
    name: "TELUS Business Connect",
    what: "average handling time per order",
  },
  {
    id: "desk",
    href: `${PORTFOLIO_URL}#proof`,
    figure: "0",
    name: "Invoice Desk",
    what: "unsafe approvals on 92 synthetic test invoices",
  },
];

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
  return (
    <div className="wrap">
      <Board
        className="home"
        wires={PROOF.map((p) => ({ from: "sheet", to: p.id, kind: "strong" }))}
      >
        <div>
          <h1 className="big">
            Put your job next to <em>the proof</em>
          </h1>
          <p className="sub">
            Paste a job description. Each requirement gets connected to something Maaz has really
            done, or left open if there&apos;s no evidence.
          </p>
          <div className="paper" data-from="sheet">
            <div className="tabs" role="group" aria-label="What do you have?">
              {(Object.keys(MODES) as Mode[]).map((m) => (
                <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}>
                  {MODES[m].tab}
                </button>
              ))}
            </div>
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
          <div className="me">
            <Image
              src="/maaz.webp"
              alt="Maaz Mahmood Fazal"
              width={128}
              height={128}
              priority
              unoptimized
            />
            <div>
              <b>Maaz Mahmood Fazal</b>
              <span className="muted">AI Engineer, Riyadh</span>
              <span className="open-to">Open to roles, 15 days&apos; notice</span>
            </div>
          </div>
          {PROOF.map((p) => (
            <a
              key={p.id}
              className="proof"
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
        <p className="muted">Quick questions</p>
        <ul>
          {STARTERS.map((q) => (
            <li key={q}>
              <button type="button" onClick={() => onAsk(q, false)}>
                {q}
              </button>
            </li>
          ))}
        </ul>
        <p className="muted">
          An AI assistant answers from Maaz&apos;s public portfolio and code. If the answer
          isn&apos;t there, it says so.
        </p>
      </div>
    </div>
  );
}
