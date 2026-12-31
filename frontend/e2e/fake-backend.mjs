// A fake of the real backend for the E2E tests: /health and a scripted POST /chat. It never
// calls a model. Events follow backend/app/api/events.py (a type-sync test guards the shapes).

import { createServer } from "node:http";

const PORT = Number(process.env.PORT ?? 8787);
const ALLOWED_ORIGIN = process.env.ALLOWED_ORIGIN ?? "http://localhost:3100";
const PAUSE_MS = 40;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const step = (name, status, ms = null, detail = null) => ({ event: "step", name, status, ms, detail });

const CLAIM = "At TELUS he built a call-routing assistant.";

// Sample data for the job match: made-up verdicts on a made-up job description.
const JOB_MATCH = {
  event: "job_match",
  role_title: "AI Engineer, Agentic Systems",
  summary: "Sample data: most requirements are covered by production agent work. Two are gaps.",
  matches: [
    ["4+ years of professional software or automation experience", "strong", [["Experience: 6+ years, 5 industries.", [1]]]],
    ["Hands-on experience with LangGraph or a similar agent orchestration framework", "strong", [["The review flow runs as a LangGraph graph with conditional routing and human review.", [2]]]],
    ["Experience deploying solutions on Azure AI Foundry", "strong", [["A certificate of insurance agent for a US insurance client, built on Azure AI Foundry.", [2]], ["Designed and delivered the agent on Azure.", [1]]]],
    ["Strong Python skills", "strong", [["Languages: Python, SQL, VB.NET, PowerShell, REST APIs.", [3]]]],
    ["Arabic and English language skills", "partial", [["English (fluent), Arabic (basic, learning), Urdu (native).", [3]]]],
    ["Production voice agent experience", "gap", []],
    ["Willing to travel to customer sites within the GCC", "gap", []],
  ].map(([requirement, verdict, evidence]) => ({
    requirement,
    verdict,
    evidence: evidence.map(([text, sources]) => ({ text, sources })),
  })),
};

function scriptFor(question) {
  if (/requirements/i.test(question)) {
    return [
      { event: "route", route: "jobmatch", by: "rule" },
      step("jobmatch", "running"),
      step("model", "done", 2100, "1450 in, 310 out tokens"),
      step("retrieve", "done", 640, "9 chunk(s), best cosine 0.00"),
      step("check", "done", 0, "kept 6, dropped 0"),
      step("jobmatch", "done", 5200),
      JOB_MATCH,
      { event: "token", text: "The same result as text." },
      {
        event: "citations",
        citations: ["Experience", "Projects > Certificate of insurance agent", "Skills"].map(
          (title, i) => ({ n: i + 1, title, url: `http://localhost:${PORT}/source/j-0${i}` }),
        ),
        claims: [],
      },
      { event: "final", status: "answered", tokens: 1760, cost_usd: 0, ms: 5300 },
    ];
  }
  if (/book a call/i.test(question)) {
    return [
      { event: "route", route: "contact", by: "rule" },
      step("contact", "running"),
      step("contact", "done", 1),
      { event: "token", text: "This specialist is coming soon. " },
      { event: "token", text: "Please use the contact link." },
      { event: "citations", citations: [], claims: [] },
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
      claims: [{ text: CLAIM, sources: [1] }],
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
