import { expect, test } from "@playwright/test";

// T8.7: ask a starter question against the fake backend (never the real model).
test("T8.7 a starter question streams an answer with clickable citations and a trace", async ({
  page,
  context,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "What did Maaz build at TELUS?" }).click();

  // the answer streams in
  const answer = page.getByTestId("answer");
  await expect(answer).toContainText("At TELUS he built a call-routing assistant.");
  await expect(answer).toHaveAttribute("aria-busy", "false");

  // the trace is closed until someone wants it; it shows route, retrieve, model and check
  await expect(page.getByTestId("step-route")).toBeHidden();
  await page.getByText("How this was answered").click();
  for (const step of ["route", "retrieve", "model", "check"]) {
    await expect(page.getByTestId(`step-${step}`)).toBeVisible();
  }
  await expect(page.getByTestId("step-retrieve")).toContainText("12 ms");
  await expect(page.getByTestId("step-check")).toHaveAttribute("data-status", "done");
  await expect(page.getByTestId("trace-totals")).toContainText("132 tokens");

  // the citation is a real, clickable link
  const link = page.getByRole("list", { name: "Sources" }).getByRole("link", { name: /TELUS/ });
  await expect(link).toHaveAttribute("href", /\/source\/t-00$/);
  const [popup] = await Promise.all([context.waitForEvent("page"), link.click()]);
  await expect(popup).toHaveURL(/\/source\/t-00$/);
});
