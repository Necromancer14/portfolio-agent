import { execSync } from "node:child_process";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "vitest";

const BUILD_DIR = join(__dirname, "..", ".next");

const SECRET_NAMES = ["GEMINI_API_KEY", "GROQ_API_KEY", "LANGSMITH_API_KEY"];

// Shapes of real keys: Google, Groq, LangSmith, generic "sk-".
const KEY_PATTERNS = [
  /AIza[0-9A-Za-z_-]{35}/,
  /gsk_[A-Za-z0-9]{20,}/,
  /lsv2_[a-z]+_[A-Za-z0-9]{20,}/,
  /sk-[A-Za-z0-9]{20,}/,
];

function listFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    if (name === "cache") return [];
    return statSync(path).isDirectory() ? listFiles(path) : [path];
  });
}

// T0.8: grep the built UI output for key names and key-shaped strings.
test("T0.8 built UI contains no API key names or key-shaped strings", () => {
  execSync("npx next build", { cwd: join(__dirname, ".."), stdio: "pipe" });

  const hits: string[] = [];
  for (const file of listFiles(BUILD_DIR)) {
    const text = readFileSync(file, "latin1");
    for (const name of SECRET_NAMES) {
      if (text.includes(name)) hits.push(`${file}: ${name}`);
    }
    for (const pattern of KEY_PATTERNS) {
      if (pattern.test(text)) hits.push(`${file}: matches ${pattern}`);
    }
  }
  expect(hits).toEqual([]);
}, 240_000);
