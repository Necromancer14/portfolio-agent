import { expect, test, type Page } from "@playwright/test";

const JD = [
  "AI Engineer, Agentic Systems",
  "",
  "Requirements",
  ...Array.from({ length: 150 }, (_, i) => `- Line ${i + 1}: Python, LangGraph and Azure in production`),
].join("\n");

async function expectNoSidewaysScroll(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(overflow).toBe(0);
}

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
    const send = page.getByRole("button", { name: "Connect it" });
    await expect(send).toBeInViewport();
    await send.click();

    // first the connections, each requirement with its verdict
    await expect(page.getByRole("heading", { name: /^4 of 7 requirements/ })).toBeVisible();
    const cites = page.getByRole("link", { name: /^Source 1: Experience/ });
    await expect(cites.first()).toBeVisible();
    await expectNoSidewaysScroll(page);
    if (name === "desktop") {
      // every wire has found both its ends
      const drawn = page.locator(".wires path[d]");
      await expect(drawn).toHaveCount(await page.locator(".wires path").count());
    }
    await page.getByRole("button", { name: "Table" }).click();

    const table = page.getByRole("table", { name: /AI Engineer/ });
    await expect(table.getByRole("row")).toHaveCount(8); // the header and 7 requirements
    await expect(table.getByTestId("verdict").last()).toHaveText("Gap");
    await expect(table.getByRole("link", { name: /^Source 1: Experience/ }).first()).toBeVisible();
    await expectNoSidewaysScroll(page);
  });
}
