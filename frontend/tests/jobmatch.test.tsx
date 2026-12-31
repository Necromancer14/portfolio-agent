import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import Chat, { MAX_INPUT_CHARS } from "../components/Chat";
import { evidenceCards } from "../components/JobMatch";
import { SAMPLE_JOB } from "../lib/site";
import type { ChatEvent } from "../lib/types";
import { FINAL, controlledResponse } from "./stream-helpers";

beforeEach(() => {
  vi.stubGlobal("crypto", { randomUUID: () => "00000000-0000-4000-8000-000000000001" });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const JD = `AI Engineer\n\nRequirements\n${"- Python and LangGraph in production\n".repeat(200)}`.trim();

const EVENTS: ChatEvent[] = [
  { event: "route", route: "jobmatch", by: "rule" },
  {
    event: "job_match",
    role_title: "AI Engineer",
    summary: "A close fit on agents, with one gap.",
    matches: [
      {
        requirement: "Python",
        verdict: "strong",
        evidence: [{ text: "Built agents in Python.", sources: [1, 2] }],
      },
      { requirement: "Arabic", verdict: "partial", evidence: [{ text: "Basic.", sources: [2] }] },
      { requirement: "Voice agents", verdict: "gap", evidence: [] },
    ],
  },
  { event: "token", text: "1. Python: Strong match." },
  {
    event: "citations",
    citations: [
      { n: 1, title: "Experience > Oz", url: "https://x.test/oz" },
      { n: 2, title: "Skills", url: "https://x.test/skills" },
    ],
    claims: [],
  },
  FINAL,
];

const box = () => screen.getByRole("textbox");
const send = () => screen.getByRole("button", { name: /^(ask|connect it)$/i });

async function show(events: ChatEvent[], question = JD) {
  const stream = controlledResponse();
  const fetchFn = vi.fn().mockResolvedValue(stream.response);
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  fireEvent.change(box(), { target: { value: question } });
  await act(async () => {
    fireEvent.click(send());
  });
  await act(async () => {
    stream.send(events);
    stream.close();
  });
  await screen.findByTestId("trace-totals");
  return fetchFn;
}

// ---- the paste box

test("T8b.4 a long job description is pasted and sent whole, line breaks included", async () => {
  expect(JD.length).toBeGreaterThan(7000);
  const fetchFn = await show(EVENTS);
  expect(box().tagName).toBe("TEXTAREA");
  expect(JSON.parse(fetchFn.mock.calls[0][1].body as string).question).toBe(JD);
});

test("T8b.4 Enter sends, Shift+Enter and an unfinished IME word do not", async () => {
  const stream = controlledResponse();
  const fetchFn = vi.fn().mockResolvedValue(stream.response);
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  fireEvent.change(box(), { target: { value: "Hello?" } });
  fireEvent.keyDown(box(), { key: "Enter", shiftKey: true });
  fireEvent.keyDown(box(), { key: "Enter", isComposing: true });
  expect(fetchFn).not.toHaveBeenCalled();
  await act(async () => {
    fireEvent.keyDown(box(), { key: "Enter" });
  });
  expect(fetchFn).toHaveBeenCalledTimes(1);
});

test("T8b.4 text over the limit is kept, explained and cannot be sent", () => {
  const fetchFn = vi.fn();
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  fireEvent.change(box(), { target: { value: "x".repeat(MAX_INPUT_CHARS + 1) } });
  expect(screen.getByText(/20,001 of 20,000 characters/)).toBeTruthy();
  expect((send() as HTMLButtonElement).disabled).toBe(true);
  fireEvent.keyDown(box(), { key: "Enter" });
  expect(fetchFn).not.toHaveBeenCalled();
});

test("T8b.4 a pasted job description is folded in the conversation, a question is not", async () => {
  await show(EVENTS);
  const folded = screen.getByText(/pasted text, \d+ words/i).closest("details");
  expect(folded?.open).toBe(false);
  expect(folded?.textContent).toContain("Python and LangGraph");
  cleanup();
  await show([EVENTS[0], FINAL], "Does he know Python?");
  expect(screen.queryByText(/pasted text/i)).toBeNull();
});

// ---- the connections

test("a job match shows what connects, requirement by requirement", async () => {
  await show(EVENTS);
  expect(screen.getByRole("heading", { level: 2 }).textContent).toBe(
    "1 of 3 requirements connect to real work",
  );
  const lines = ["Python", "Arabic", "Voice agents"].map((name) =>
    screen.getByRole("button", { name: new RegExp(name) }),
  );
  expect(lines.map((b) => b.textContent)).toEqual([
    "PythonStrong",
    "ArabicPartial",
    "Voice agentsGap",
  ]);
  // choosing a line follows it; choosing it again lets go
  fireEvent.click(lines[0]);
  expect(lines[0].getAttribute("aria-pressed")).toBe("true");
  expect(document.querySelectorAll(".wires .dim")).toHaveLength(2);
  fireEvent.click(lines[0]);
  expect(document.querySelectorAll(".wires .dim")).toHaveLength(0);
});

test("evidence from one source is one card, and a gap is a wire that ends nowhere", () => {
  const { cards, wires } = evidenceCards([
    { requirement: "A", verdict: "partial", evidence: [{ text: "One.", sources: [1] }] },
    {
      requirement: "B",
      verdict: "strong",
      evidence: [
        { text: "One.", sources: [1] },
        { text: "Two.", sources: [1, 2] },
        { text: "No source.", sources: [] },
      ],
    },
    { requirement: "C", verdict: "gap", evidence: [] },
  ]);
  expect(cards.map((c) => [c.key, c.verdict, c.items.length])).toEqual([
    ["card-1", "strong", 2],
    ["card-other", "strong", 1],
  ]);
  expect(wires).toEqual([
    { from: "req-0", to: "card-1", kind: "partial" },
    { from: "req-1", to: "card-1", kind: "strong" },
    { from: "req-1", to: "card-other", kind: "strong" },
    { from: "req-2", to: null, kind: "gap" },
  ]);
});

test("the sample job asks with the sample text", async () => {
  const stream = controlledResponse();
  const fetchFn = vi.fn().mockResolvedValue(stream.response);
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Try a sample job" }));
  });
  expect(JSON.parse(fetchFn.mock.calls[0][1].body as string).question).toBe(SAMPLE_JOB);
  expect(screen.getByText(/finding evidence for each requirement/i)).toBeTruthy();
});

// ---- the table

const openTable = () => fireEvent.click(screen.getByRole("button", { name: "Table" }));

test("T8b.5 the job match is a table of requirement, verdict and evidence", async () => {
  await show(EVENTS);
  openTable();
  const table = screen.getByRole("table", { name: /AI Engineer/ });
  expect(within(table).getAllByRole("columnheader").map((h) => h.textContent)).toEqual([
    "Requirement",
    "Verdict",
    "Evidence",
  ]);
  const rows = within(table).getAllByRole("row").slice(1);
  expect(rows.map((r) => within(r).getByTestId("verdict").textContent)).toEqual([
    "Strong",
    "Partial",
    "Gap",
  ]);
  expect(rows[0].textContent).toContain("Built agents in Python.");
  expect(rows[2].textContent).toContain("No evidence found");
  // the summary replaces the text version of the same result
  const answer = screen.getByTestId("answer");
  expect(answer.textContent).toBe("A close fit on agents, with one gap.");
});

test("T8b.5 every evidence line links to its sources", async () => {
  await show(EVENTS);
  openTable();
  const row = within(screen.getByRole("table")).getAllByRole("row")[1];
  const links = within(row).getAllByRole("link");
  expect(links.map((a) => a.getAttribute("href"))).toEqual([
    "https://x.test/oz",
    "https://x.test/skills",
  ]);
  expect(links[0].getAttribute("aria-label")).toBe("Source 1: Experience > Oz");
});

test("T8b.5 a job match without the table event still shows its text", async () => {
  await show(EVENTS.filter((e) => e.event !== "job_match"));
  expect(screen.queryByRole("table")).toBeNull();
  await waitFor(() =>
    expect(screen.getByTestId("answer").textContent).toBe("1. Python: Strong match."),
  );
});
