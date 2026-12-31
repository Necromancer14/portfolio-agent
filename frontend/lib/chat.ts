// What the page keeps for one question: pure state, updated by SSE events.

import type {
  ChatEvent,
  Citation,
  EvidenceItem,
  FinalEvent,
  JobMatchEvent,
  RouteEvent,
  StepEvent,
} from "./types";

export type StepRow = Omit<StepEvent, "event">;

export type Message = {
  id: number;
  question: string;
  asJob: boolean; // sent from "Paste a job"; the route decides once it is known
  answer: string;
  route: Omit<RouteEvent, "event"> | null;
  steps: StepRow[];
  jobMatch: Omit<JobMatchEvent, "event"> | null;
  citations: Citation[];
  claims: EvidenceItem[]; // the answer sentence by sentence; empty for a fixed message
  final: Omit<FinalEvent, "event"> | null;
  error: string | null;
  timedOut: boolean; // the error is a backend that went silent
  done: boolean; // final or error received, or the request failed
};

export function newMessage(id: number, question: string, asJob = false): Message {
  return {
    id,
    question,
    asJob,
    answer: "",
    route: null,
    steps: [],
    jobMatch: null,
    citations: [],
    claims: [],
    final: null,
    error: null,
    timedOut: false,
    done: false,
  };
}

/** One event applied to a message. A step with a name already in the list replaces that row
 * (running, then done), so the trace shows one row per step. */
export function applyEvent(message: Message, event: ChatEvent): Message {
  switch (event.event) {
    case "route":
      return { ...message, route: { route: event.route, by: event.by } };
    case "step": {
      const row: StepRow = {
        name: event.name,
        status: event.status,
        ms: event.ms,
        detail: event.detail,
      };
      const at = message.steps.findIndex((s) => s.name === row.name);
      const steps = [...message.steps];
      if (at === -1) steps.push(row);
      else steps[at] = row;
      return { ...message, steps };
    }
    case "token":
      return { ...message, answer: message.answer + event.text };
    case "citations":
      // the UI and the backend deploy separately: an older backend sends no claims
      return { ...message, citations: event.citations, claims: event.claims ?? [] };
    case "job_match":
      return {
        ...message,
        jobMatch: {
          role_title: event.role_title,
          summary: event.summary,
          matches: event.matches,
        },
      };
    case "final":
      return {
        ...message,
        final: {
          status: event.status,
          tokens: event.tokens,
          cost_usd: event.cost_usd,
          ms: event.ms,
        },
        done: true,
      };
    case "error":
      return { ...message, error: event.message, done: true };
  }
}

export const isJob = (m: Message) => (m.route ? m.route.route === "jobmatch" : m.asJob);

/** Something to read has arrived, so the waiting line makes room for it. */
export const hasContent = (m: Message) => m.answer !== "" || m.jobMatch !== null;

export type Station = "done" | "now" | "cut" | "next";

/** The four stations of the waiting line. The backend sends the steps of a specialist when it has
 * finished, so between the route and the answer the other three are all in progress: the page
 * does not claim to know which one. */
export function stations(m: Message): Station[] {
  const current: Station = m.error ? "cut" : "now";
  if (!m.route) return [current, "next", "next", "next"];
  return m.error ? ["done", "cut", "next", "next"] : ["done", "now", "now", "now"];
}

/** A short name for a source. The section path of a portfolio page starts with the page's
 * heading, which says nothing; a README's last heading alone can say too little. */
export function sourceName({ title, url }: Citation): { name: string; place: string } {
  const place = url.startsWith("https://github.com/") ? "GitHub" : "Portfolio";
  const path = title.split(" > ");
  if (title === "index.html") return { name: "Portfolio overview", place };
  if (title === "README.md") return { name: "Portfolio README", place };
  return { name: place === "GitHub" ? path.slice(-2).join(": ") : path[path.length - 1], place };
}
