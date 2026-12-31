import Image from "next/image";

import { CONTACT_URL, CV_URL, PORTFOLIO_URL, THEME_KEY } from "../lib/site";

function switchTheme() {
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
          <Image src="/maaz.webp" alt="" width={40} height={40} unoptimized />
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
        <a className="btn" href={CONTACT_URL} target="_blank" rel="noreferrer">
          Contact<span className="wide-only">&nbsp;Maaz</span>
        </a>
      </div>
    </header>
  );
}
