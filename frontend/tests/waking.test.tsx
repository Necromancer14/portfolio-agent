import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import Health from "../components/Health";

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function pendingHealth() {
  let resolve!: (value: unknown) => void;
  const promise = new Promise((r) => (resolve = r));
  vi.stubGlobal("fetch", vi.fn().mockReturnValue(promise));
  return () =>
    resolve({ ok: true, json: async () => ({ status: "ok", version: "abc1234" }) });
}

// Module 8 step 5: waking-up state while the backend cold-starts (first /health over 3 s).
test("shows the waking-up state when /health takes more than 3 seconds", async () => {
  const answer = pendingHealth();
  render(<Health apiUrl="http://api.test" />);

  await act(async () => {
    await vi.advanceTimersByTimeAsync(2999);
  });
  expect(screen.queryByText(/waking up/i)).toBeNull();

  await act(async () => {
    await vi.advanceTimersByTimeAsync(2);
  });
  const status = screen.getByRole("status");
  expect(status.textContent).toMatch(/waking up/i);

  await act(async () => {
    answer();
    await vi.advanceTimersByTimeAsync(0);
  });
  expect(screen.getByRole("status").dataset.version).toBe("abc1234");
  expect(screen.queryByText(/waking up/i)).toBeNull();
});

test("never shows the waking-up state when /health answers in time", async () => {
  const answer = pendingHealth();
  render(<Health apiUrl="http://api.test" />);
  await act(async () => {
    await vi.advanceTimersByTimeAsync(500);
    answer();
    await vi.advanceTimersByTimeAsync(0);
  });
  expect(screen.getByRole("status").dataset.version).toBe("abc1234");
  await act(async () => {
    await vi.advanceTimersByTimeAsync(5000);
  });
  expect(screen.queryByText(/waking up/i)).toBeNull();
});
