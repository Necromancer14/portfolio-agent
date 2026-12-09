import type { Message } from "../lib/chat";

type Props = { message: Message; defaultOpen: boolean };

// What the agent checked, one row per step. A native <details> keeps it keyboard-operable.
export default function TracePanel({ message, defaultOpen }: Props) {
  const { route, steps, final } = message;
  return (
    <details className="trace" open={defaultOpen}>
      <summary>Trace</summary>
      <ol>
        {route && (
          <li data-testid="step-route" data-status="done">
            <span className="status">done</span>
            <span className="name">route</span>
            <span className="detail">
              {route.route} (by {route.by})
            </span>
          </li>
        )}
        {steps.map((step) => (
          <li key={step.name} data-testid={`step-${step.name}`} data-status={step.status}>
            <span className="status">{step.status}</span>
            <span className="name">{step.name}</span>
            {step.detail && <span className="detail">{step.detail}</span>}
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
