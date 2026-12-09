// A fake of the real backend for the E2E tests: /health and a scripted POST /chat. It never
// calls a model. Events follow backend/app/api/events.py (a type-sync test guards the shapes).

import { createServer } from "node:http";

const PORT = Number(process.env.PORT ?? 8787);
const ALLOWED_ORIGIN = process.env.ALLOWED_ORIGIN ?? "http://localhost:3100";
const PAUSE_MS = 40;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const step = (name, status, ms = null, detail = null) => ({ event: "step", name, status, ms, detail });

const CLAIM = "At TELUS he built a call-routing assistant.";

function scriptFor(question) {
  if (/book a call/i.test(question)) {
    return [
      { event: "route", route: "contact", by: "rule" },
      step("contact", "running"),
      step("contact", "done", 1),
      { event: "token", text: "This specialist is coming soon. " },
      { event: "token", text: "Please use the contact link." },
      { event: "citations", citations: [] },
      { event: "final", status: "unavailable", tokens: 0, cost_usd: 0, ms: 5 },
    ];
  }
  return [
    { event: "route", route: "research", by: "model" },
    step("router", "done", 210, "10 in, 2 out tokens"),
    step("research", "running"),
    step("retrieve", "done", 12, "1 chunk(s), best cosine 0.90"),
    step("model", "done", 400, "100 in, 20 out tokens"),
    step("check", "done", 3, "kept 1, dropped 0"),
    step("research", "done", 420),
    ...CLAIM.split(/(?<= )/).map((text) => ({ event: "token", text })),
    {
      event: "citations",
      citations: [
        { n: 1, title: "Experience > TELUS", url: `http://localhost:${PORT}/source/t-00` },
      ],
    },
    { event: "final", status: "answered", tokens: 132, cost_usd: 0, ms: 900 },
  ];
}

function cors(res) {
  res.setHeader("Access-Control-Allow-Origin", ALLOWED_ORIGIN);
  res.setHeader("Access-Control-Allow-Methods", "GET, POST");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
}

const server = createServer(async (req, res) => {
  cors(res);
  if (req.method === "OPTIONS") {
    res.writeHead(204).end();
  } else if (req.method === "GET" && req.url === "/health") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ status: "ok", version: "e2e" }));
  } else if (req.method === "GET" && req.url?.startsWith("/source/")) {
    res.writeHead(200, { "Content-Type": "text/html" });
    res.end("<!doctype html><title>Source</title><p>Fake source chunk.</p>");
  } else if (req.method === "POST" && req.url === "/chat") {
    let body = "";
    for await (const chunk of req) body += chunk;
    const { question = "" } = JSON.parse(body || "{}");
    res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" });
    for (const event of scriptFor(question)) {
      res.write(`event: ${event.event}\ndata: ${JSON.stringify(event)}\n\n`);
      await sleep(PAUSE_MS);
    }
    res.end();
  } else {
    res.writeHead(404).end();
  }
});

server.listen(PORT, () => console.log(`fake backend on http://localhost:${PORT}`));
