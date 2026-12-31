import { expect, test } from "@playwright/test";

// A visitor whose system asks for less motion sees the finished page at once, and nothing moves.
test("no motion when the system asks for less", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/");
  await expect(page.locator("html")).toHaveAttribute("data-motion", "off");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect
    .poll(() =>
      page.evaluate(
        () => document.getAnimations().filter((a) => a.playState === "running").length,
      ),
    )
    .toBe(0);
  // nothing is left half way
  for (const figure of ["95%", "15 to 3 min"]) {
    await expect(page.getByText(figure).first()).toBeVisible();
  }

  await page.getByRole("button", { name: "Animations on or off" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-motion", "on");
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-motion", "on");
});
