import { expect, test, type Page } from "@playwright/test";

// Tab (or Shift+Tab) until the element matching `selector` has focus.
async function tabTo(page: Page, selector: string, key = "Tab") {
  for (let i = 0; i < 20; i++) {
    if (await page.evaluate((s) => document.activeElement?.matches(s) ?? false, selector)) return;
    await page.keyboard.press(key);
  }
  throw new Error(`never reached ${selector} with ${key}`);
}

// T8.8: keyboard only: ask, read, open the trace. (The meeting form is step 4, Module 8b.)
test("T8.8 ask, read and open the trace using only the keyboard", async ({ page }) => {
  await page.goto("/");

  await tabTo(page, "#ask-input");
  await page.keyboard.type("What did Maaz build at TELUS?");
  await page.keyboard.press("Enter");

  await expect(page.getByTestId("answer").first()).toContainText("call-routing assistant");
  await expect(page.getByTestId("trace-totals")).toHaveCount(1);
  // focus is back in the input without a click
  await expect(page.locator("#ask-input")).toBeFocused();

  await page.keyboard.type("Can I book a call with Maaz?");
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("trace-totals")).toHaveCount(2);
  await expect(page.locator("#ask-input")).toBeFocused();

  // the second answer's trace is closed; open it with the keyboard
  const second = page.locator("details.trace").nth(1);
  await expect(second).not.toHaveAttribute("open", "");
  await page.keyboard.press("Shift+Tab"); // the previous stop before the input
  await expect(second.locator("summary")).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.locator("details.trace").nth(1)).toHaveAttribute("open", "");
  await expect(page.getByTestId("step-route").nth(1)).toBeVisible();
});
