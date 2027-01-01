import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import Chat, { GIVE_UP_AFTER_MS, SLOW_AFTER_MS } from "../components/Chat";
import { CONTACT_URL, GITHUB_URL, INVOICE_DESK_URL, THEME_KEY, WORKBAY_DEMO_URL } from "../lib/site";
import type { ChatEvent } from "../lib/types";
import { FINAL, ROUTE, controlledResponse } from "./stream-helpers";

beforeEach(() => {
  vi.stubGlobal("crypto", { randomUUID: () => "00000000-0000-4000-8000-000000000001" });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const box = () => screen.getByRole("textbox") as HTMLTextAreaElement;

async function ask(question: string) {
  fireEvent.change(box(), { target: { value: question } });
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: /^(ask|connect it)$/i }));
  });
}

// T8.2: token events grow the answer in order.
test("T8.2 token events append to the answer in order", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("What did he build at TELUS?");

  await act(async () => stream.send([ROUTE, { event: "token", text: "He built " }]));
  await waitFor(() => expect(screen.getByTestId("answer").textContent).toBe("He built "));

  await act(async () => stream.send([{ event: "token", text: "a call-routing assistant." }]));
  await waitFor(() =>
    expect(screen.getByTestId("answer").textContent).toBe("He built a call-routing assistant."),
  );
  await act(async () => {
    stream.send([FINAL]);
    stream.close();
  });
});

test("the question is sent with a session id kept for the whole page life", async () => {
  const fetchFn = vi
    .fn()
    .mockImplementation(async () => {
      const s = controlledResponse();
      s.send([ROUTE, FINAL]);
      s.close();
      return s.response;
    });
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  await ask("First?");
  await waitFor(() => expect(screen.getByRole("button", { name: /^ask$/i })).toBeTruthy());
  await ask("Second?");
  const bodies = fetchFn.mock.calls.map(([, init]) => JSON.parse(init.body as string));
  expect(fetchFn.mock.calls[0][0]).toBe("http://api.test/chat");
  expect(bodies).toEqual([
    { session_id: "00000000-0000-4000-8000-000000000001", question: "First?" },
    { session_id: "00000000-0000-4000-8000-000000000001", question: "Second?" },
  ]);
});

// T8.3: step events render trace rows with status and ms.
test("T8.3 step events render trace rows with status and ms", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("What did he build at TELUS?");

  await act(async () =>
    stream.send([
      ROUTE,
      { event: "step", name: "research", status: "running", ms: null, detail: null },
      { event: "step", name: "retrieve", status: "done", ms: 12, detail: "3 chunk(s)" },
      { event: "token", text: "He built " }, // the trace comes with the answer
    ]),
  );
  const retrieve = await screen.findByTestId("step-retrieve");
  expect(retrieve.getAttribute("data-status")).toBe("done");
  expect(retrieve.textContent).toContain("12 ms");
  expect(screen.getByTestId("step-research").getAttribute("data-status")).toBe("running");
  expect(screen.getByTestId("step-route").textContent).toMatch(/research/);

  // the same step later turns done: one row, not two
  await act(async () =>
    stream.send([{ event: "step", name: "research", status: "done", ms: 700, detail: null }]),
  );
  await waitFor(() =>
    expect(screen.getByTestId("step-research").getAttribute("data-status")).toBe("done"),
  );
  expect(screen.getAllByTestId("step-research")).toHaveLength(1);
  await act(async () => {
    stream.send([FINAL]);
    stream.close();
  });
  const totals = await screen.findByTestId("trace-totals");
  expect(totals.textContent).toContain("132");
  expect(totals.textContent).toContain("840 ms");
});

test("citations render as numbered links", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("What did he build at TELUS?");
  await act(async () => {
    stream.send([
      ROUTE,
      { event: "token", text: "Answer." },
      { event: "citations", citations: [{ n: 1, title: "Experience > TELUS", url: "https://x.test/t" }], claims: [] },
      FINAL,
    ]);
    stream.close();
  });
  const link = await screen.findByRole("link", { name: /TELUS/ });
  expect(link.getAttribute("href")).toBe("https://x.test/t");
  expect(link.textContent).toMatch(/1/);
});

// T8.4: error event gives a friendly message and a retry button.
test("T8.4 error event shows a friendly message and a retry button that asks again", async () => {
  const first = controlledResponse();
  const second = controlledResponse();
  const fetchFn = vi.fn().mockResolvedValueOnce(first.response).mockResolvedValueOnce(second.response);
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  await ask("What did he build at TELUS?");
  await act(async () => {
    first.send([
      ROUTE,
      { event: "error", code: "model_unavailable", message: "Please try again in a moment." },
    ]);
    first.close();
  });
  expect((await screen.findByRole("alert")).textContent).toContain("Please try again");

  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: /try again/i }));
  });
  expect(fetchFn).toHaveBeenCalledTimes(2);
  expect(JSON.parse(fetchFn.mock.calls[1][1].body as string).question).toBe(
    "What did he build at TELUS?",
  );
  await act(async () => {
    second.send([ROUTE, { event: "token", text: "Fine." }, FINAL]);
    second.close();
  });
  await waitFor(() => expect(screen.getByTestId("answer").textContent).toBe("Fine."));
  expect(screen.queryByRole("alert")).toBeNull();
});

test("T8.4 a network failure also shows the friendly message", async () => {
  const fetchFn = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  await ask("Anything?");
  const alert = await screen.findByRole("alert");
  expect(alert.textContent).not.toContain("Failed to fetch");
  expect(screen.getByRole("button", { name: /try again/i })).toBeTruthy();
});

// T8.5: unmount during a stream aborts the request, no state update warning.
test("T8.5 unmount during a stream aborts the request and warns about nothing", async () => {
  const errors = vi.spyOn(console, "error").mockImplementation(() => {});
  const stream = controlledResponse();
  const fetchFn = vi.fn().mockResolvedValue(stream.response);
  const { unmount } = render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  await ask("What did he build at TELUS?");
  await act(async () => stream.send([ROUTE, { event: "token", text: "Partial " }]));
  await waitFor(() => expect(screen.getByTestId("answer").textContent).toBe("Partial "));

  const signal = fetchFn.mock.calls[0][1].signal as AbortSignal;
  expect(signal.aborted).toBe(false);
  unmount();
  expect(signal.aborted).toBe(true);

  // the server keeps talking after the page is gone: nothing may blow up or warn
  try {
    stream.send([{ event: "token", text: "late" }]);
    stream.close();
  } catch {
    // the aborted reader may already have cancelled the stream
  }
  await new Promise((resolve) => setTimeout(resolve, 20));
  expect(errors).not.toHaveBeenCalled();
});

test("the input is disabled while streaming and enabled again after final", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("Hello?");
  const input = box();
  expect(input.disabled).toBe(true);
  await act(async () => {
    stream.send([ROUTE, { event: "token", text: "Hi." }, FINAL]);
    stream.close();
  });
  await waitFor(() => expect(input.disabled).toBe(false));
});

test("starter questions: only the specialists that work, clicking one asks it", async () => {
  const stream = controlledResponse();
  const fetchFn = vi.fn().mockResolvedValue(stream.response);
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  const starters = within(screen.getByRole("group", { name: /quick questions/i })).getAllByRole("button");
  expect(starters).toHaveLength(3);
  expect(starters.map((b) => b.textContent).join(" ")).not.toMatch(/github|invoice|book a call/i);
  const label = starters[0].textContent ?? "";
  await act(async () => {
    fireEvent.click(starters[0]);
  });
  expect(JSON.parse(fetchFn.mock.calls[0][1].body as string).question).toBe(label);
  await act(async () => {
    stream.send([ROUTE, FINAL]);
    stream.close();
  });
});

// Live finding: a stuck backend call left the page on "running" with no message.
test("a slow answer says so, and a silent backend ends in an error with Retry", async () => {
  vi.useFakeTimers();
  try {
    const fetchFn = vi.fn().mockImplementation(async (_url: string, init: RequestInit) => {
      const stream = controlledResponse();
      stream.send([ROUTE]);
      init.signal?.addEventListener("abort", () => stream.fail());
      return stream.response;
    });
    render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
    await ask("What did he build at TELUS?");
    expect(screen.queryByText(/still working/i)).toBeNull();
    await act(async () => vi.advanceTimersByTimeAsync(SLOW_AFTER_MS));
    expect(screen.getByText(/still working/i)).toBeTruthy();
    await act(async () => vi.advanceTimersByTimeAsync(GIVE_UP_AFTER_MS));
    expect(screen.getByRole("alert").textContent).toMatch(/no answer after two minutes/i);
    expect(screen.getByRole("alert").textContent).toMatch(/your question is still here/i);
    expect(screen.queryByText(/still working/i)).toBeNull();
    expect(screen.getByRole("button", { name: /try again/i })).toBeTruthy();
  } finally {
    vi.useRealTimers();
  }
});

// ---- the "Connected" page

const states = () =>
  within(screen.getByRole("list", { name: "Progress" }))
    .getAllByRole("listitem")
    .map((li) => li.getAttribute("data-state"));

test("the waiting line shows what is known, and is cut where the request failed", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("What did he build at TELUS?");
  expect(states()).toEqual(["now", "next", "next", "next"]);
  await act(async () => stream.send([ROUTE]));
  await waitFor(() => expect(states()).toEqual(["done", "now", "now", "now"]));
  await act(async () => {
    stream.send([{ event: "error", code: "model_unavailable", message: "Busy. Please try again." }]);
    stream.close();
  });
  await waitFor(() => expect(states()).toEqual(["done", "cut", "next", "next"]));
});

test("the waiting line goes away when the answer starts", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("Hello?");
  await act(async () => stream.send([ROUTE, { event: "token", text: "Hi " }]));
  await screen.findByTestId("answer");
  expect(screen.queryByRole("list", { name: "Progress" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Stop" })).toBeNull();
});

test("Stop cancels the request and gives the question back", async () => {
  const stream = controlledResponse();
  const fetchFn = vi.fn().mockResolvedValue(stream.response);
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  await ask("What did he build at TELUS?");
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
  });
  expect((fetchFn.mock.calls[0][1].signal as AbortSignal).aborted).toBe(true);
  expect(screen.getByRole("heading", { level: 1 }).textContent).toMatch(/next to the proof/i);
  expect(box().value).toBe("What did he build at TELUS?");
  expect(box().disabled).toBe(false);
});

test("every sentence of an answer shows its sources, in the order of the answer", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("What did he build at TELUS?");
  await act(async () => {
    stream.send([
      ROUTE,
      { event: "token", text: "He automated orders. It uses APIs." },
      {
        event: "citations",
        citations: [
          { n: 1, title: "Root > TELUS", url: "https://x.test/t" },
          { n: 2, title: "Root > Experience", url: "https://x.test/e" },
        ],
        claims: [
          { text: "He automated orders.", sources: [1] },
          { text: "It uses APIs.", sources: [1, 2] },
        ],
      },
      FINAL,
    ]);
    stream.close();
  });
  const cites = await within(screen.getByTestId("answer")).findAllByRole("link");
  expect(cites.map((a) => a.getAttribute("aria-label"))).toEqual([
    "Source 1: Root > TELUS",
    "Source 1: Root > TELUS",
    "Source 2: Root > Experience",
  ]);
  const cards = within(screen.getByRole("list", { name: "Sources" })).getAllByRole("link");
  expect(cards.map((a) => a.textContent)).toEqual([
    "Source 1, PortfolioTELUS",
    "Source 2, PortfolioExperience",
  ]);
});

test("a backend without claims (deployed later than the page) still shows answer and sources", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("What did he build at TELUS?");
  const old = {
    event: "citations",
    citations: [{ n: 1, title: "Root > TELUS", url: "https://x.test/t" }],
  } as unknown as ChatEvent;
  await act(async () => {
    stream.send([ROUTE, { event: "token", text: "He automated orders." }, old, FINAL]);
    stream.close();
  });
  await screen.findByRole("link", { name: /TELUS/ });
  expect(screen.getByTestId("answer").textContent).toBe("He automated orders.");
});

test("the contact address in a fixed message is a link", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("What is his favourite colour?");
  const text = `I can only answer from Maaz's public portfolio. You can ask him directly: ${CONTACT_URL}`;
  await act(async () => {
    stream.send([ROUTE, { event: "token", text }, { ...FINAL, status: "abstained" } as ChatEvent]);
    stream.close();
  });
  const link = await within(screen.getByTestId("answer")).findByRole("link", { name: "contact Maaz" });
  expect(link.getAttribute("href")).toBe(CONTACT_URL);
});

test("the name in the header goes back to the start", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("Hello?");
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Back to the start" }));
  });
  expect(screen.getByRole("heading", { level: 1 })).toBeTruthy();
  expect(box().disabled).toBe(false);
});

test("the visitor's choice of light or dark is kept", () => {
  document.documentElement.dataset.theme = "dark";
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn()} />);
  fireEvent.click(screen.getByRole("button", { name: /dark and light/i }));
  expect(document.documentElement.dataset.theme).toBe("light");
  expect(localStorage.getItem(THEME_KEY)).toBe("light");
});

async function showReply(text: string) {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("A question");
  await act(async () => {
    stream.send([ROUTE, { event: "token", text }, FINAL]);
    stream.close();
  });
  await waitFor(() => expect(screen.getByTestId("answer").getAttribute("aria-busy")).toBe("false"));
  return screen.getByTestId("answer");
}

// The fixed replies of STUB_MESSAGES in backend/app/graph/harness.py.
test.each([
  [
    `I can't book meetings or pass on messages. You can reach Maaz through the contact section of his portfolio: ${CONTACT_URL}`,
    "contact Maaz",
    "https://necromancer14.github.io/maazmahmoodfazal-portfolio/#contact",
  ],
  [
    `I can't browse GitHub from this chat, but I can answer questions about Maaz's projects. His public repositories are on his GitHub profile: ${GITHUB_URL}`,
    "GitHub profile",
    "https://github.com/Necromancer14",
  ],
  [
    `I can't check invoices in this chat. You can try Maaz's Invoice Desk demo, which uses made-up data and can take about a minute to wake up: ${INVOICE_DESK_URL}`,
    "Invoice Desk demo",
    "https://invoice-desk-ct8w.onrender.com",
  ],
])("a fixed reply links its address: %s", async (text, name, href) => {
  const answer = await showReply(text);
  const links = within(answer).getAllByRole("link");
  expect(links.map((a) => [a.textContent, a.getAttribute("href")])).toEqual([[name, href]]);
  expect(links[0].getAttribute("target")).toBe("_blank");
  expect(links[0].getAttribute("rel")).toBe("noreferrer");
});

test("a listed address keeps the full stop after it", async () => {
  const answer = await showReply(`See ${GITHUB_URL}.`);
  expect(answer.textContent).toBe("See GitHub profile.");
  expect(within(answer).getAllByRole("link")).toHaveLength(1);
});

test("the Workbay demo address in an answer is a link", async () => {
  const answer = await showReply(`There is a public demo at ${WORKBAY_DEMO_URL}, with made-up data.`);
  const link = within(answer).getByRole("link", { name: "Workbay demo" });
  expect(link.getAttribute("href")).toBe("https://workbay-demo.pages.dev");
});

// Answers contain model output, so only the listed addresses may become links.
test.each([
  "https://example.test/page",
  `${GITHUB_URL}x`,
  `${GITHUB_URL}/some-repo`,
  `${GITHUB_URL}?tab=repositories`,
  `http://example.test/?to=${GITHUB_URL}`,
  "https://invoice-desk-ct8w.onrender.com.example.test",
])("any other address stays plain text: %s", async (url) => {
  const text = `This is a first sentence that is long enough to lead. See ${url} for more.`;
  const answer = await showReply(text);
  expect(within(answer).queryAllByRole("link")).toHaveLength(0);
  expect(answer.textContent).toBe(text);
});
