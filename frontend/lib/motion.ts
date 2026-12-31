// Whether the page may move. The visitor's system setting decides, and the switch on the start
// page overrules it. CSS reads <html data-motion="off">; scripts ask motionOk().

export const MOTION_KEY = "motion";

export function motionOk(): boolean {
  if (typeof window.matchMedia !== "function") return false; // tests
  return document.documentElement.dataset.motion !== "off";
}

/** Sets data-motion from the saved choice, or else from the system setting. */
export function restoreMotion(): void {
  let saved: string | null = null;
  try {
    saved = localStorage.getItem(MOTION_KEY);
  } catch {
    // storage can be blocked: the system setting decides
  }
  const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
  document.documentElement.dataset.motion = saved ?? (reduced ? "off" : "on");
}

export function switchMotion(): void {
  const next = document.documentElement.dataset.motion === "off" ? "on" : "off";
  document.documentElement.dataset.motion = next;
  try {
    localStorage.setItem(MOTION_KEY, next);
  } catch {
    // the choice then lasts until the page is closed
  }
}
