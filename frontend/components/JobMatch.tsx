"use client";

import { useState } from "react";

import { sourceName, type Message } from "../lib/chat";
import type { Citation, JobMatchRow, Verdict } from "../lib/types";
import { Cites } from "./Answer";
import Board, { type Wire } from "./Board";
import JobMatchTable, { GAP_TEXT, VERDICT_LABEL } from "./JobMatchTable";
import Words, { turn } from "./Words";

type Match = NonNullable<Message["jobMatch"]>;
type Props = { match: Match; citations: Citation[]; busy: boolean };

type Card = { key: string; source: number | null; verdict: Verdict; items: JobMatchRow["evidence"] };

/** One card per source, holding every line of evidence that comes from it first. */
export function evidenceCards(matches: JobMatchRow[]): { cards: Card[]; wires: Wire[] } {
  const cards = new Map<string, Card>();
  const wires: Wire[] = [];
  matches.forEach((row, i) => {
    const from = `req-${i}`;
    if (row.evidence.length === 0) wires.push({ from, to: null, kind: "gap" });
    for (const item of row.evidence) {
      const source = item.sources[0] ?? null;
      const key = `card-${source ?? "other"}`;
      const card = cards.get(key) ?? { key, source, verdict: row.verdict, items: [] };
      if (row.verdict === "strong") card.verdict = "strong";
      if (!card.items.some((known) => known.text === item.text)) card.items.push(item);
      cards.set(key, card);
      if (!wires.some((w) => w.from === from && w.to === key)) {
        wires.push({ from, to: key, kind: row.verdict });
      }
    }
  });
  return { cards: [...cards.values()], wires };
}

function headline(matches: JobMatchRow[]): string {
  const strong = matches.filter((m) => m.verdict === "strong").length;
  if (strong === 0) return "No requirement connects strongly to public work";
  if (strong === matches.length) return `All ${strong} requirements connect to real work`;
  return `${strong} of ${matches.length} requirements connect to real work`;
}

function CardTitle({ source, citations }: { source: number | null; citations: Citation[] }) {
  const citation = citations.find((c) => c.n === source);
  if (!citation) return <b>Maaz&apos;s public work</b>;
  return (
    <a href={citation.url} target="_blank" rel="noreferrer" title={citation.title}>
      <b>{sourceName(citation).name}</b>
    </a>
  );
}

function Connections({ match, citations }: Omit<Props, "busy">) {
  const [picked, setPicked] = useState<number | null>(null);
  const { cards, wires } = evidenceCards(match.matches);
  const from = picked === null ? null : `req-${picked}`;
  const lit = new Set(wires.filter((w) => w.from === from).map((w) => w.to));
  return (
    <>
      <Board
        className="match-board"
        wires={wires.map((w) => ({ ...w, dim: from !== null && w.from !== from }))}
      >
        <div className="paper job">
          <h3>{match.role_title ?? "The job"}</h3>
          <ul>
            {match.matches.map((row, i) => (
              <li key={i} className="rise" style={turn(i)}>
                <button
                  type="button"
                  data-from={`req-${i}`}
                  aria-pressed={picked === i}
                  onClick={() => setPicked(picked === i ? null : i)}
                >
                  <span>{row.requirement}</span>
                  <i data-verdict={row.verdict}>{VERDICT_LABEL[row.verdict]}</i>
                </button>
              </li>
            ))}
          </ul>
          <p>
            Select a line to follow it.
            {match.matches.some((m) => m.verdict === "gap") &&
              " An open line means no evidence was found in the public content."}
          </p>
        </div>
        <ul className="evidence">
          {cards.map((card, i) => (
            <li
              key={card.key}
              className={`card port rise${from !== null && !lit.has(card.key) ? " dim" : ""}`}
              style={turn(i + 3)}
              data-to={card.key}
              data-verdict={card.verdict}
            >
              <CardTitle source={card.source} citations={citations} />
              {card.items.map((item) => (
                <p key={item.text}>
                  {item.text}
                  <Cites sources={item.sources} citations={citations} />
                </p>
              ))}
            </li>
          ))}
        </ul>
      </Board>
      {/* phone: each requirement directly above its evidence */}
      <ol className="match-stack">
        {match.matches.map((row, i) => (
          <li key={i} className="reveal" data-verdict={row.verdict}>
            <div className="paper">
              <span>{row.requirement}</span>
              <i data-verdict={row.verdict}>{VERDICT_LABEL[row.verdict]}</i>
            </div>
            {row.evidence.length === 0 ? (
              <p className="none">{GAP_TEXT}</p>
            ) : (
              <div className="card" data-verdict={row.verdict}>
                {row.evidence.map((item) => (
                  <p key={item.text}>
                    {item.text}
                    <Cites sources={item.sources} citations={citations} />
                  </p>
                ))}
              </div>
            )}
          </li>
        ))}
      </ol>
    </>
  );
}

export default function JobMatch({ match, citations, busy }: Props) {
  const [view, setView] = useState<"connections" | "table">("connections");
  return (
    <>
      <div className="match-head">
        <div>
          <h2>
            <Words text={headline(match.matches)} />
          </h2>
          {/* the headline in one picture: a block for every requirement */}
          <div className="score" aria-hidden="true">
            {match.matches.map((row, i) => (
              <i key={i} data-verdict={row.verdict} style={turn(i)} />
            ))}
          </div>
        </div>
        <div className="views" role="group" aria-label="View">
          {(["connections", "table"] as const).map((v) => (
            <button key={v} type="button" aria-pressed={view === v} onClick={() => setView(v)}>
              {v === "connections" ? "Connections" : "Table"}
            </button>
          ))}
        </div>
      </div>
      <p className="sub rise" data-testid="answer" aria-live="polite" aria-busy={busy}>
        {match.summary}
      </p>
      {view === "connections" ? (
        <Connections match={match} citations={citations} />
      ) : (
        <JobMatchTable match={match} citations={citations} />
      )}
    </>
  );
}
