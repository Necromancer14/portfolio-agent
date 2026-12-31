"use client";

import { useEffect, useState } from "react";

type HealthResponse = { status: string; version: string };

// The free-tier backend sleeps after 15 minutes idle, and its first request takes about a
// minute. When /health has not answered after this long, say so instead of looking broken.
export const WAKING_AFTER_MS = 3000;
export const WAKING_TEXT =
  "The assistant is waking up, which can take up to a minute. You can already paste your job.";
export const UNREACHABLE_TEXT =
  "The assistant can't be reached right now. Please try again in a few minutes.";

type Props = { apiUrl?: string; wakingAfterMs?: number };

/** Calls /health when the page opens, which also wakes the backend before the first question. */
export default function Health({
  apiUrl = process.env.NEXT_PUBLIC_API_URL,
  wakingAfterMs = WAKING_AFTER_MS,
}: Props) {
  const [text, setText] = useState(apiUrl ? "" : "NEXT_PUBLIC_API_URL is not set");
  const [version, setVersion] = useState<string>();

  useEffect(() => {
    if (!apiUrl) return;
    let cancelled = false;
    const timer = setTimeout(() => {
      if (!cancelled) setText(WAKING_TEXT);
    }, wakingAfterMs);
    fetch(`${apiUrl}/health`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<HealthResponse>;
      })
      .then((body) => {
        if (cancelled) return;
        setText("");
        setVersion(body.version);
      })
      .catch(() => {
        if (!cancelled) setText(UNREACHABLE_TEXT);
      })
      .finally(() => clearTimeout(timer));
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [apiUrl, wakingAfterMs]);

  // Says nothing while all is well. The version stays in the page source, to check a deploy.
  return (
    <p role="status" className="health" data-version={version}>
      {text}
    </p>
  );
}
