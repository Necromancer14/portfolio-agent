"use client";

import { useEffect, useRef } from "react";

import { motionOk } from "../lib/motion";

const TYPE_MS = 42;
const HOLD_MS = 2200;

type Props = { lines: readonly string[]; onLine?: (line: number | null) => void };

/** Examples that type themselves into the empty box. Decoration: the box has its own label. */
export default function TypedHint({ lines, onLine }: Props) {
  const el = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    let line = 0;
    let length = 0;
    const tick = () => {
      if (!motionOk()) {
        if (el.current) el.current.textContent = lines[0];
        onLine?.(null);
        timer = setTimeout(tick, HOLD_MS); // motion can be switched on again
        return;
      }
      const text = lines[line];
      length += 1;
      if (el.current) el.current.textContent = text.slice(0, length);
      if (length === 1) onLine?.(null);
      if (length < text.length) {
        timer = setTimeout(tick, TYPE_MS);
        return;
      }
      onLine?.(line);
      line = (line + 1) % lines.length;
      length = 0;
      timer = setTimeout(tick, HOLD_MS);
    };
    timer = setTimeout(tick, 1100); // after the page has arrived
    return () => clearTimeout(timer);
  }, [lines, onLine]);
  return (
    <p className="typed" aria-hidden="true">
      <span ref={el} />
    </p>
  );
}
