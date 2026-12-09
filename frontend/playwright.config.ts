import { defineConfig } from "@playwright/test";

// E2E runs the built UI against a fake backend (e2e/fake-backend.mjs): never the real model.
const UI_PORT = 3100;
const API_PORT = 8787;

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? "github" : "list",
  use: { baseURL: `http://localhost:${UI_PORT}`, trace: "retain-on-failure" },
  projects: [{ name: "chromium", use: { browserName: "chromium" } }],
  webServer: [
    {
      command: "node e2e/fake-backend.mjs",
      url: `http://localhost:${API_PORT}/health`,
      env: { PORT: String(API_PORT), ALLOWED_ORIGIN: `http://localhost:${UI_PORT}` },
      reuseExistingServer: false,
    },
    {
      command: `npm run dev -- -p ${UI_PORT}`,
      url: `http://localhost:${UI_PORT}`,
      env: { NEXT_PUBLIC_API_URL: `http://localhost:${API_PORT}` },
      reuseExistingServer: false,
      timeout: 120_000,
    },
  ],
});
