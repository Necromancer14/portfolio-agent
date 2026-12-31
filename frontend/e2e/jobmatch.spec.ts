import { expect, test } from "@playwright/test";

const JD = [
  "AI Engineer, Agentic Systems",
  "",
  "Requirements",
  ...Array.from({ length: 150 }, (_, i) => `- Line ${i + 1}: Python, LangGraph and Azure in production`),
].join("\n");

// T8b.6: paste a long job description and read the table, on a desktop and on a phone.
for (const [name, viewport] of [
  ["desktop", { width: 1280, height: 900 }],
  ["phone", { width: 375, height: 812 }],
] as const) {
  test(`T8b.6 a long job description becomes a table (${name})`, async ({ page }) => {
    await page.setViewportSize(viewport);
    await page.goto("/");
    const box = page.locator("#ask-input");
    await box.fill(JD);
    await expect(box).toHaveValue(JD);
    // the box grows, then scrolls: the button stays on the screen
    await expect(page.getByRole("button", { name: "Ask", exact: true })).toBeInViewport();
    await page.getByRole("button", { name: "Ask", exact: true }).click();

    const table = page.getByRole("table", { name: /AI Engineer/ });
    await expect(table.getByRole("row")).toHaveCount(8); // the header and 7 requirements
    await expect(table.getByTestId("verdict").last()).toHaveText("Gap");
    await expect(table.getByRole("link", { name: /^Source 1: Experience/ }).first()).toBeVisible();
    // no sideways scroll
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    );
    expect(overflow).toBe(0);
  });
}
