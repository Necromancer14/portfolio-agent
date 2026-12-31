import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";

import Health from "../components/Health";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

// T0.6: Health component with a mocked fetch renders the version string.
// It is in the page source, not in the text: a visitor has no use for it.
test("T0.6 the page carries the backend version and shows no message", async () => {
  const fetchMock = vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({ status: "ok", version: "abc1234" }),
  });
  vi.stubGlobal("fetch", fetchMock);

  render(<Health apiUrl="http://api.test" />);

  const status = screen.getByRole("status");
  await waitFor(() => expect(status.dataset.version).toBe("abc1234"));
  expect(status.textContent).toBe("");
  expect(fetchMock).toHaveBeenCalledWith("http://api.test/health");
});

test("says so when the backend cannot be reached", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
  render(<Health apiUrl="http://api.test" />);
  expect(await screen.findByText(/can't be reached right now/i)).toBeTruthy();
});
