"use client";

import { useEffect, useState } from "react";

type HealthResponse = { status: string; version: string };

// The free-tier backend sleeps after 15 minutes idle, and its first request takes about a
// minute. When /health has not answered after this long, say so instead of looking broken.
export const WAKING_AFTER_MS = 3000;
export const WAKING_TEXT = "Waking up the backend (the free tier sleeps; this can take a minute)...";

type Props = { apiUrl?: string; wakingAfterMs?: number };

export default function Health({
  apiUrl = process.env.NEXT_PUBLIC_API_URL,
  wakingAfterMs = WAKING_AFTER_MS,
}: Props) {
  const [text, setText] = useState(
    apiUrl ? "Checking backend..." : "NEXT_PUBLIC_API_URL is not set",
  );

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
        if (!cancelled) setText(`Backend version: ${body.version}`);
      })
      .catch(() => {
        if (!cancelled) setText("Backend unreachable");
      })
      .finally(() => clearTimeout(timer));
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [apiUrl, wakingAfterMs]);

  return (
    <p role="status" className={text === WAKING_TEXT ? "waking" : "muted"}>
      {text}
    </p>
  );
}
