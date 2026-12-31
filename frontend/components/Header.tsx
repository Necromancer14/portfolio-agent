import type { MouseEvent } from "react";

import { motionOk } from "../lib/motion";
import { CONTACT_URL, CV_URL, PORTFOLIO_URL, THEME_KEY } from "../lib/site";
import { Signature } from "./Marks";

/** The other theme opens as a circle from the button; browsers without that just switch. */
function switchTheme(event: MouseEvent<HTMLButtonElement>) {
  if (!document.startViewTransition || !motionOk()) {
    applyTheme();
    return;
  }
  const box = event.currentTarget.getBoundingClientRect();
  const x = box.left + box.width / 2;
  const y = box.top + box.height / 2;
  const far = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
  void document.startViewTransition(applyTheme).ready.then(
    () => {
      const at = `at ${x}px ${y}px`;
      document.documentElement.animate(
        { clipPath: [`circle(0 ${at})`, `circle(${far}px ${at})`] },
        { duration: 620, easing: "ease-in-out", pseudoElement: "::view-transition-new(root)" },
      );
    },
    () => undefined, // skipped by the browser: the theme has changed anyway
  );
}

function applyTheme() {
  const root = document.documentElement;
  const next = root.dataset.theme === "light" ? "dark" : "light";
  root.dataset.theme = next;
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch {
    // storage can be blocked: the choice then lasts until the page is closed
  }
}

export default function Header({ onHome }: { onHome: () => void }) {
  return (
    <header className="top">
      <div className="wrap">
        <button type="button" className="who" onClick={onHome} aria-label="Back to the start">
          <Signature />
          <span>
            <b>
              Maaz<span className="wide-only"> Mahmood Fazal</span>
            </b>
            <small>AI Engineer</small>
          </span>
        </button>
        <a className="btn wide-only" href={PORTFOLIO_URL} target="_blank" rel="noreferrer">
          Portfolio
        </a>
        <a className="btn" href={CV_URL} target="_blank" rel="noreferrer">
          <span className="wide-only">Download&nbsp;</span>CV
        </a>
        <button
          type="button"
          className="btn icon"
          aria-label="Switch between dark and light"
          onClick={switchTheme}
        >
          <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
            <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
          </svg>
        </button>
        <a className="btn main" href={CONTACT_URL} target="_blank" rel="noreferrer">
          Contact<span className="wide-only">&nbsp;Maaz</span>
        </a>
      </div>
    </header>
  );
}
