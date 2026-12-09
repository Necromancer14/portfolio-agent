// SSE events of POST /chat. Mirrors backend/app/api/events.py; tests/types-sync.test.ts
// compares EVENT_FIELDS and EVENT_ENUMS with lib/events.schema.json (exported from the
// Pydantic models), so drift on either side fails a test.

export type RouteEvent = { event: "route"; route: string; by: "rule" | "model" };

export type StepStatus = "running" | "done" | "failed" | "review";
export type StepEvent = {
  event: "step";
  name: string;
  status: StepStatus;
  ms: number | null;
  detail: string | null;
};

export type TokenEvent = { event: "token"; text: string };

export type Citation = { n: number; title: string; url: string };
export type CitationsEvent = { event: "citations"; citations: Citation[] };

export type FinalStatus = "answered" | "abstained" | "refused" | "unavailable";
export type FinalEvent = {
  event: "final";
  status: FinalStatus;
  tokens: number;
  cost_usd: number;
  ms: number;
};

export type ErrorEvent = { event: "error"; code: string; message: string };

export type ChatEvent =
  | RouteEvent
  | StepEvent
  | TokenEvent
  | CitationsEvent
  | FinalEvent
  | ErrorEvent;

export type EventName = ChatEvent["event"];

type Fields<E> = Record<keyof E, true>;

// Every field of every event (`satisfies` makes a missing or extra key a type error).
export const EVENT_FIELDS = {
  route: { event: true, route: true, by: true } satisfies Fields<RouteEvent>,
  step: { event: true, name: true, status: true, ms: true, detail: true } satisfies Fields<StepEvent>,
  token: { event: true, text: true } satisfies Fields<TokenEvent>,
  citations: { event: true, citations: true } satisfies Fields<CitationsEvent>,
  final: {
    event: true,
    status: true,
    tokens: true,
    cost_usd: true,
    ms: true,
  } satisfies Fields<FinalEvent>,
  error: { event: true, code: true, message: true } satisfies Fields<ErrorEvent>,
} as const satisfies Record<EventName, object>;

export const CITATION_FIELDS = { n: true, title: true, url: true } satisfies Fields<Citation>;

// The allowed values of every enum-valued field.
export const EVENT_ENUMS = {
  route: { by: ["rule", "model"] satisfies RouteEvent["by"][] },
  step: { status: ["running", "done", "failed", "review"] satisfies StepStatus[] },
  final: { status: ["answered", "abstained", "refused", "unavailable"] satisfies FinalStatus[] },
} as const;

export const EVENT_NAMES = Object.keys(EVENT_FIELDS) as EventName[];

export const SESSION_ERROR_MESSAGE = "Something went wrong. Please try again.";
