import { sourceName, type Message } from "../lib/chat";
import { CONTACT_URL } from "../lib/site";
import type { Citation } from "../lib/types";
import Board, { type Wire } from "./Board";
import Words, { turn } from "./Words";

/** The number of a source, linked. The citations arrive just after the text that uses them. */
export function Cites({ sources, citations }: { sources: number[]; citations: Citation[] }) {
  return sources.map((n) => {
    const source = citations.find((c) => c.n === n);
    return source ? (
      <a
        key={n}
        className="cite"
        href={source.url}
        target="_blank"
        rel="noreferrer"
        title={source.title}
        aria-label={`Source ${n}: ${source.title}`}
      >
        {n}
      </a>
    ) : null;
  });
}

// The first sentence, however the text continues. Too short a start ("At HachiAi Inc.") waits
// for the next full stop.
const FIRST_SENTENCE = /^[\s\S]{40,}?[.!?]\s/;

/** Text that has no claims (yet): while it streams, a fixed message, or an older backend. */
function PlainText({ text }: { text: string }) {
  const lead = FIRST_SENTENCE.exec(text)?.[0] ?? text;
  const rest = text.slice(lead.length);
  const [before, after] = rest.split(CONTACT_URL);
  return (
    <>
      <p className="lead">{lead}</p>
      {rest && (
        <p className="rest">
          {before}
          {after !== undefined && (
            <a href={CONTACT_URL} target="_blank" rel="noreferrer">
              contact Maaz
            </a>
          )}
          {after}
        </p>
      )}
    </>
  );
}

export default function Answer({ message }: { message: Message }) {
  const { answer, claims, citations, done } = message;
  const wires: Wire[] = claims.flatMap((claim, i) =>
    claim.sources.map((n) => ({ from: `claim-${i}`, to: `source-${n}`, kind: "strong" as const })),
  );
  return (
    <Board className="answer-board" wires={wires}>
      <div className="said" data-testid="answer" aria-live="polite" aria-busy={!done}>
        {claims.length === 0 ? (
          <PlainText text={answer} />
        ) : (
          claims.map((claim, i) => (
            <p
              key={i}
              className={i === 0 ? "lead" : "rest rise"}
              style={turn(i + 2)}
              data-from={`claim-${i}`}
            >
              {i === 0 ? <Words text={claim.text} /> : claim.text}
              <Cites sources={claim.sources} citations={citations} />
            </p>
          ))
        )}
      </div>
      {citations.length > 0 && (
        <ol className="sources" aria-label="Sources">
          {citations.map((c, i) => {
            const { name, place } = sourceName(c);
            return (
              <li key={c.n} className="rise" style={turn(i + 3)}>
                <a
                  className="card tilt port"
                  data-to={`source-${c.n}`}
                  href={c.url}
                  target="_blank"
                  rel="noreferrer"
                  title={c.title}
                >
                  <small>
                    Source {c.n}, {place}
                  </small>
                  <b>{name}</b>
                </a>
              </li>
            );
          })}
        </ol>
      )}
    </Board>
  );
}
