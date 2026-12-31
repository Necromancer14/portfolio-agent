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
export type EvidenceItem = { text: string; sources: number[] }; // sources: Citation.n
// claims: the answer sentence by sentence, each with its sources
export type CitationsEvent = { event: "citations"; citations: Citation[]; claims: EvidenceItem[] };

export type Verdict = "strong" | "partial" | "gap";
export type JobMatchRow = { requirement: string; verdict: Verdict; evidence: EvidenceItem[] };
export type JobMatchEvent = {
  event: "job_match";
  role_title: string | null;
  summary: string;
  matches: JobMatchRow[];
};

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
  | JobMatchEvent
  | FinalEvent
  | ErrorEvent;

export type EventName = ChatEvent["event"];

type Fields<E> = Record<keyof E, true>;

// Every field of every event (`satisfies` makes a missing or extra key a type error).
export const EVENT_FIELDS = {
  route: { event: true, route: true, by: true } satisfies Fields<RouteEvent>,
  step: { event: true, name: true, status: true, ms: true, detail: true } satisfies Fields<StepEvent>,
  token: { event: true, text: true } satisfies Fields<TokenEvent>,
  citations: { event: true, citations: true, claims: true } satisfies Fields<CitationsEvent>,
  job_match: {
    event: true,
    role_title: true,
    summary: true,
    matches: true,
  } satisfies Fields<JobMatchEvent>,
  final: {
    event: true,
    status: true,
    tokens: true,
    cost_usd: true,
    ms: true,
  } satisfies Fields<FinalEvent>,
  error: { event: true, code: true, message: true } satisfies Fields<ErrorEvent>,
} as const satisfies Record<EventName, object>;

// The objects inside events, by their name in the schema.
export const OBJECT_FIELDS = {
  Citation: { n: true, title: true, url: true } satisfies Fields<Citation>,
  JobMatchRow: { requirement: true, verdict: true, evidence: true } satisfies Fields<JobMatchRow>,
  EvidenceItem: { text: true, sources: true } satisfies Fields<EvidenceItem>,
} as const;

export const VERDICTS = ["strong", "partial", "gap"] as const satisfies Verdict[];

// The allowed values of every enum-valued field.
export const EVENT_ENUMS = {
  route: { by: ["rule", "model"] satisfies RouteEvent["by"][] },
  step: { status: ["running", "done", "failed", "review"] satisfies StepStatus[] },
  final: { status: ["answered", "abstained", "refused", "unavailable"] satisfies FinalStatus[] },
} as const;

export const EVENT_NAMES = Object.keys(EVENT_FIELDS) as EventName[];

export const SESSION_ERROR_MESSAGE = "Something went wrong. Please try again.";
