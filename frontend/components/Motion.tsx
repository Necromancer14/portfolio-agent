"use client";

import { useEffect, useRef } from "react";

import { motionOk, restoreMotion } from "../lib/motion";

const PULL = 0.12; // how far a button follows the pointer
const TILT = 7; // degrees, at the edge of a card

/** The moving background and everything that follows the pointer, as on the portfolio: the glow,
 * the round cursor, buttons that lean towards it, cards that tilt, and the ripple of a click.
 * One set of listeners for the whole page; it only writes CSS variables. */
export default function Motion() {
  const cursor = useRef<HTMLDivElement>(null);
  const glow = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (!root.dataset.motion) restoreMotion(); // normally set before the first paint
    const canHover = window.matchMedia?.("(hover: hover) and (pointer: fine)").matches ?? false;
    let held: HTMLElement | null = null;
    let frame = 0;

    function release() {
      for (const name of ["--bx", "--by", "--px", "--py", "--rx", "--ry"]) {
        held?.style.removeProperty(name);
      }
      held = null;
    }

    function follow(x: number, y: number) {
      if (!motionOk()) {
        delete root.dataset.cursor;
        release();
        return;
      }
      const target = document.elementFromPoint(x, y);
      root.dataset.cursor = target?.closest("textarea") ? "text" : "round";
      if (glow.current) glow.current.style.transform = `translate(${x}px, ${y}px)`;
      if (cursor.current) {
        cursor.current.style.transform = `translate(${x}px, ${y}px)`;
        cursor.current.dataset.big = String(Boolean(target?.closest("a, button, summary")));
      }
      const el = target?.closest<HTMLElement>(".btn, .key, .tilt") ?? null;
      if (el !== held) release();
      if (!el) return;
      held = el;
      const box = el.getBoundingClientRect();
      const dx = x - box.left - box.width / 2;
      const dy = y - box.top - box.height / 2;
      el.style.setProperty("--bx", `${x - box.left}px`);
      el.style.setProperty("--by", `${y - box.top}px`);
      if (el.classList.contains("tilt")) {
        el.style.setProperty("--rx", `${(-dy / box.height) * TILT}deg`);
        el.style.setProperty("--ry", `${(dx / box.width) * TILT}deg`);
      } else {
        el.style.setProperty("--px", `${dx * PULL}px`);
        el.style.setProperty("--py", `${dy * PULL}px`);
      }
    }

    let at: [number, number] | null = null; // the last place of the pointer
    function later() {
      if (!at) return;
      const [x, y] = at;
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => follow(x, y));
    }

    function onMove(event: PointerEvent) {
      at = [event.clientX, event.clientY];
      later();
    }

    // the page can change under a pointer that stands still, for example after a click
    const watch = new MutationObserver(later);

    function onDown(event: PointerEvent) {
      const button = event.target instanceof Element && event.target.closest(".btn, .key");
      if (!button || !motionOk()) return;
      const box = button.getBoundingClientRect();
      const ripple = document.createElement("span");
      ripple.className = "ripple";
      ripple.style.left = `${event.clientX - box.left}px`;
      ripple.style.top = `${event.clientY - box.top}px`;
      ripple.addEventListener("animationend", () => ripple.remove());
      button.append(ripple);
    }

    // the header makes room while reading down, and comes back on the way up
    let last = window.scrollY;
    function onScroll() {
      later();
      const now = window.scrollY;
      if (Math.abs(now - last) < 8) return;
      root.dataset.header = now > last && now > 120 ? "away" : "here";
      last = now;
    }

    if (canHover) {
      window.addEventListener("pointermove", onMove, { passive: true });
      for (const part of document.querySelectorAll(".shell, main")) {
        watch.observe(part, { childList: true });
      }
    }
    window.addEventListener("pointerdown", onDown, { passive: true });
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      cancelAnimationFrame(frame);
      watch.disconnect();
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerdown", onDown);
      window.removeEventListener("scroll", onScroll);
      delete root.dataset.cursor;
      delete root.dataset.header;
    };
  }, []);

  return (
    <div aria-hidden="true">
      <div className="backdrop">
        <i />
        <i />
        <div ref={glow} className="glow" />
      </div>
      <div className="scrolled" />
      <div ref={cursor} className="cursor" />
    </div>
  );
}
