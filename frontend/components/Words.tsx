import type { CSSProperties } from "react";

/** A CSS variable for the place in a row, so that things arrive one after the other. */
export const turn = (i: number) => ({ "--i": i }) as CSSProperties;

/** Text that arrives word by word. The text itself is all there from the start. */
export default function Words({ text, from = 0 }: { text: string; from?: number }) {
  return text.split(/(\s+)/).map((part, i) =>
    i % 2 === 1 || part === "" ? (
      part
    ) : (
      <span key={i} className="word" style={turn(from + i / 2)}>
        {part}
      </span>
    ),
  );
}
