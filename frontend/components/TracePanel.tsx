import type { Message } from "../lib/chat";

// Plain names for the backend's step names; a name that is not here is shown as it is.
const STEP_LABEL: Record<string, string> = {
  router: "Ask the model which specialist fits",
  retrieve: "Search the portfolio and code",
  model: "Write the answer",
  check: "Check it against the sources",
  cache: "Reuse a saved answer",
  guard: "Safety check",
  limit: "Stop at the limit",
  budget: "Check the daily budget",
  research: "Research specialist, in total",
  jobmatch: "Job match specialist, in total",
};

export const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

// What the assistant did, one row per step, for those who want to know. A native <details>
// keeps it keyboard-operable.
export default function TracePanel({ message }: { message: Message }) {
  const { route, steps, final, error } = message;
  return (
    <details className="trace">
      <summary>
        {error ? "What happened" : "How this was answered"}
        {final && <span className="ms">{seconds(final.ms)}</span>}
      </summary>
      <ol>
        {route && (
          <li data-testid="step-route" data-status="done">
            <span className="name">Choose a specialist</span>
            <span className="detail">
              {route.route} (by {route.by})
            </span>
          </li>
        )}
        {steps.map((step) => (
          <li key={step.name} data-testid={`step-${step.name}`} data-status={step.status}>
            <span className="name">{STEP_LABEL[step.name] ?? step.name}</span>
            <span className="detail">
              {step.status !== "done" && <span className="status">{step.status}</span>}
              {step.detail}
            </span>
            {step.ms !== null && <span className="ms">{step.ms} ms</span>}
          </li>
        ))}
      </ol>
      {final && (
        <p className="totals" data-testid="trace-totals">
          {final.status} · {final.tokens} tokens · ${final.cost_usd.toFixed(4)} · {final.ms} ms
        </p>
      )}
    </details>
  );
}
