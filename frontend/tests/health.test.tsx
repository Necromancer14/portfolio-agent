import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";

import Health from "../components/Health";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

// T0.6: Health component with a mocked fetch renders the version string.
test("T0.6 renders the backend version", async () => {
  const fetchMock = vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({ status: "ok", version: "abc1234" }),
  });
  vi.stubGlobal("fetch", fetchMock);

  render(<Health apiUrl="http://api.test" />);

  expect(await screen.findByText(/abc1234/)).toBeTruthy();
  expect(fetchMock).toHaveBeenCalledWith("http://api.test/health");
});
