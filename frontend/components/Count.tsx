"use client";

import { useLayoutEffect, useRef } from "react";

import { motionOk } from "../lib/motion";

const DURATION_MS = 1200;

/** A number that runs from one value to the other once, when it appears. */
export default function Count({ from, to }: { from: number; to: number }) {
  const el = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const node = el.current;
    if (!node || !motionOk()) return;
    let frame = 0;
    const start = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, Math.max(0, (now - start) / DURATION_MS));
      node.textContent = String(Math.round(from + (to - from) * (1 - (1 - t) ** 3)));
      if (t < 1) frame = requestAnimationFrame(step);
    };
    step(start);
    return () => {
      cancelAnimationFrame(frame);
      node.textContent = String(to);
    };
  }, [from, to]);
  return <span ref={el}>{to}</span>;
}
