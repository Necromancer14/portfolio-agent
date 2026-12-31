// What the page keeps for one question: pure state, updated by SSE events.

import type {
  ChatEvent,
  Citation,
  FinalEvent,
  JobMatchEvent,
  RouteEvent,
  StepEvent,
} from "./types";

export type StepRow = Omit<StepEvent, "event">;

export type Message = {
  id: number;
  question: string;
  answer: string;
  route: Omit<RouteEvent, "event"> | null;
  steps: StepRow[];
  jobMatch: Omit<JobMatchEvent, "event"> | null;
  citations: Citation[];
  final: Omit<FinalEvent, "event"> | null;
  error: string | null;
  done: boolean; // final or error received, or the request failed
};

export function newMessage(id: number, question: string): Message {
  return {
    id,
    question,
    answer: "",
    route: null,
    steps: [],
    jobMatch: null,
    citations: [],
    final: null,
    error: null,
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
      return { ...message, citations: event.citations };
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
