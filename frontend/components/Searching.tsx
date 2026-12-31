import Board, { type Wire } from "./Board";
import { turn } from "./Words";

const ROWS = [0, 1, 2];
const WIRES: Wire[] = [
  { from: "ask-0", to: "find-0", kind: "seek" },
  { from: "ask-0", to: "find-1", kind: "seek" },
  { from: "ask-1", to: "find-1", kind: "seek" },
  { from: "ask-2", to: "find-2", kind: "seek" },
];

/** The answer's own shape while it is being made: empty lines, empty cards, and light running
 * between them. The waiting line above says in words what is happening. */
export default function Searching() {
  return (
    <div className="searching" aria-hidden="true">
      <Board className="answer-board" wires={WIRES}>
        <div className="said">
          {ROWS.map((i) => (
            <div key={i} className="ghost-text" data-from={`ask-${i}`} style={turn(i)}>
              <i />
              <i />
            </div>
          ))}
        </div>
        <div className="sources">
          {ROWS.map((i) => (
            <div key={i} className="ghost-card" data-to={`find-${i}`} style={turn(i)}>
              <i />
              <i />
            </div>
          ))}
        </div>
      </Board>
    </div>
  );
}
