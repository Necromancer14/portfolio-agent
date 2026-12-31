import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import Chat from "../components/Chat";
import Count from "../components/Count";
import Words from "../components/Words";
import { motionOk, restoreMotion } from "../lib/motion";

const root = document.documentElement;

function system({ reduced }: { reduced: boolean }) {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: query.includes("reduced-motion") && reduced,
  }));
}

beforeEach(() => {
  localStorage.clear();
  delete root.dataset.motion;
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("the system setting decides, until the visitor chooses", () => {
  system({ reduced: true });
  restoreMotion();
  expect(motionOk()).toBe(false);
  render(<Chat apiUrl="http://api.test" />);
  fireEvent.click(screen.getByRole("button", { name: /animations/i }));
  expect(motionOk()).toBe(true);
  restoreMotion(); // the next visit
  expect(motionOk()).toBe(true);
});

test("without motion a number shows its final value at once", () => {
  system({ reduced: true });
  restoreMotion();
  const { container } = render(<Count from={15} to={3} />);
  expect(container.textContent).toBe("3");
});

test("with motion a number starts at the old value and never stays there", () => {
  system({ reduced: false });
  restoreMotion();
  const { container, unmount } = render(<Count from={15} to={3} />);
  expect(container.textContent).toBe("15");
  const span = container.querySelector("span");
  unmount();
  expect(span?.textContent).toBe("3");
});

test("text that arrives word by word keeps its exact characters", () => {
  const text = "He built  two things.\nBoth run. ";
  const { container } = render(<Words text={text} />);
  expect(container.textContent).toBe(text);
});
