import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import Chat from "../components/Chat";
import { FINAL, ROUTE, controlledResponse } from "./stream-helpers";

beforeEach(() => {
  vi.stubGlobal("crypto", { randomUUID: () => "00000000-0000-4000-8000-000000000001" });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

// the box is on the paper at the start and docked under the conversation after that
const box = () => screen.getByRole("textbox");

async function ask(question: string) {
  fireEvent.change(box(), { target: { value: question } });
  await act(async () => {
    fireEvent.submit(box().closest("form")!);
  });
}

// Module 8 step 7: keyboard use, aria-live on the streaming answer, focus back to the input.
test("the streaming answer is a polite live region, busy until it is complete", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("Hello?");
  await act(async () => stream.send([ROUTE, { event: "token", text: "Hi " }]));
  const answer = await screen.findByTestId("answer");
  expect(answer.getAttribute("aria-live")).toBe("polite");
  expect(answer.getAttribute("aria-busy")).toBe("true");
  await act(async () => {
    stream.send([FINAL]);
    stream.close();
  });
  await waitFor(() => expect(answer.getAttribute("aria-busy")).toBe("false"));
});

test("focus returns to the input after the answer is complete", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("Hello?");
  const input = box();
  expect(document.activeElement).not.toBe(input); // disabled while streaming
  await act(async () => {
    stream.send([ROUTE, { event: "token", text: "Hi." }, FINAL]);
    stream.close();
  });
  await waitFor(() => expect(document.activeElement).toBe(input));
});

test("focus returns to the input after an error", async () => {
  const fetchFn = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  await ask("Hello?");
  await screen.findByRole("alert");
  await waitFor(() =>
    expect(document.activeElement).toBe(box()),
  );
});

test("the input has a visible label, and errors are announced as alerts", async () => {
  const fetchFn = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  expect(screen.getByLabelText(/paste the job description/i)).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Ask a question" }));
  expect(screen.getByLabelText(/ask about maaz/i)).toBeTruthy();
  await ask("Hello?");
  expect((await screen.findByRole("alert")).textContent).toMatch(/try again/i);
});

test("the trace is a native details element, so the keyboard can open it", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("One?");
  await act(async () => {
    stream.send([ROUTE, FINAL]);
    stream.close();
  });
  const summary = (await screen.findByText("How this was answered")).closest("summary");
  expect(summary).not.toBeNull();
  expect(summary!.parentElement?.tagName).toBe("DETAILS");
});

// The page is for recruiters: the trace is there for whoever wants it (it was open at first).
test("the trace of every answer is closed by default", async () => {
  const fetchFn = vi.fn().mockImplementation(async () => {
    const s = controlledResponse();
    s.send([ROUTE, { event: "token", text: "A." }, FINAL]);
    s.close();
    return s.response;
  });
  render(<Chat apiUrl="http://api.test" fetchFn={fetchFn} />);
  await ask("One?");
  await ask("Two?");
  await waitFor(() => expect(document.querySelectorAll("details")).toHaveLength(2));
  const [first, second] = Array.from(document.querySelectorAll("details"));
  expect(first.open).toBe(false);
  expect(second.open).toBe(false);
});

test("a screen reader is told when the answer is ready", async () => {
  const stream = controlledResponse();
  render(<Chat apiUrl="http://api.test" fetchFn={vi.fn().mockResolvedValue(stream.response)} />);
  await ask("Hello?");
  expect(screen.queryByText("The answer is ready.")).toBeNull();
  await act(async () => {
    stream.send([ROUTE, { event: "token", text: "Hi." }, FINAL]);
    stream.close();
  });
  const said = await screen.findByText("The answer is ready.");
  expect(said.getAttribute("role")).toBe("status");
});
