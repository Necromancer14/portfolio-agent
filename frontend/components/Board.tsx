"use client";

import { useLayoutEffect, useRef, type ReactNode } from "react";

import { turn } from "./Words";

export type WireKind = "strong" | "partial" | "gap" | "seek";
// `from` and `to` name elements inside the board by their data-from and data-to. A wire without
// a `to` stays open: a short line that ends in an empty ring.
export type Wire = { from: string; to: string | null; kind: WireKind; dim?: boolean; lit?: boolean };

const MIN_WIDTH = 840; // under this the board is one column and the CSS hides the wires
const OPEN_LENGTH = 52;
const RING = 6;

type Box = { x: number; y: number; w: number; h: number };

function boxIn(board: HTMLElement, el: HTMLElement): Box {
  let x = 0;
  let y = 0;
  for (let e: HTMLElement | null = el; e && e !== board; e = e.offsetParent as HTMLElement | null) {
    x += e.offsetLeft;
    y += e.offsetTop;
  }
  return { x, y, w: el.offsetWidth, h: el.offsetHeight };
}

export function wirePath(from: Box, to: Box | null, share = 0.5): string {
  const x1 = from.x + from.w;
  const y1 = Math.round(from.y + from.h * share);
  if (!to) {
    const end = x1 + OPEN_LENGTH;
    const ring = `a${RING},${RING} 0 1,1 ${RING * 2},0 a${RING},${RING} 0 1,1 ${-RING * 2},0`;
    return `M${x1},${y1} H${end} ${ring}`;
  }
  const x2 = to.x - 6;
  const y2 = Math.round(to.y + to.h / 2);
  const bend = Math.round(Math.max(40, (x2 - x1) / 2));
  return `M${x1},${y1} C${x1 + bend},${y1} ${x2 - bend},${y2} ${x2},${y2}`;
}

/** Two columns with lines between them. The lines are decoration: whatever they say is also in
 * the text (source numbers, verdicts), so they are hidden from screen readers. */
export default function Board({
  className,
  wires,
  children,
}: {
  className: string;
  wires: Wire[];
  children: ReactNode;
}) {
  const board = useRef<HTMLDivElement>(null);
  const svg = useRef<SVGSVGElement>(null);

  // Every render can move the text, so the paths are written straight to the DOM each time.
  useLayoutEffect(() => {
    const el = board.current;
    if (!el) return;
    const draw = () => {
      if (el.offsetWidth < MIN_WIDTH) return;
      const find = (side: "from" | "to", name: string) =>
        el.querySelector<HTMLElement>(`[data-${side}="${name}"]`);
      wires.forEach((wire, i) => {
        const from = find("from", wire.from);
        const to = wire.to === null ? null : find("to", wire.to);
        const group = svg.current?.children[i];
        if (!from || !group || (wire.to !== null && !to)) return;
        // several wires from one box leave it at different heights
        const siblings = wires.filter((w) => w.from === wire.from);
        const share = (siblings.indexOf(wire) + 1) / (siblings.length + 1);
        const d = wirePath(boxIn(el, from), to && boxIn(el, to), share);
        for (const path of group.children) path.setAttribute("d", d);
      });
    };
    draw();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(draw); // also when the web font arrives
    observer.observe(el);
    return () => observer.disconnect();
  });

  return (
    <div ref={board} className={`board ${className}`}>
      <svg ref={svg} className="wires" aria-hidden="true">
        {wires.map((w, i) => (
          <g
            key={`${w.from}-${w.to}`}
            className={`${w.kind}${w.dim ? " dim" : ""}${w.lit ? " lit" : ""}`}
            style={turn(i)}
          >
            {/* the line, drawn once; then the light that travels along it */}
            <path className="line" pathLength={w.kind === "strong" ? 1 : undefined} />
            {(w.kind === "strong" || w.kind === "seek") && <path className="light" pathLength={100} />}
          </g>
        ))}
      </svg>
      {children}
    </div>
  );
}
