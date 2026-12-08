"use client";

import { useEffect, useState } from "react";

type HealthResponse = { status: string; version: string };

type Props = { apiUrl?: string };

export default function Health({ apiUrl = process.env.NEXT_PUBLIC_API_URL }: Props) {
  const [text, setText] = useState(
    apiUrl ? "Checking backend..." : "NEXT_PUBLIC_API_URL is not set",
  );

  useEffect(() => {
    if (!apiUrl) return;
    let cancelled = false;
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
      });
    return () => {
      cancelled = true;
    };
  }, [apiUrl]);

  return <p>{text}</p>;
}
