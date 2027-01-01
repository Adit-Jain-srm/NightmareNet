import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const routes = [
  { name: "landing page", path: "/" },
  { name: "dashboard", path: "/dashboard" },
];

for (const { name, path } of routes) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`${name} has no automatically detectable WCAG A/AA violations (${colorScheme})`, async ({
      page,
    }) => {
      await page.emulateMedia({ colorScheme });
      await page.goto(path, { waitUntil: "domcontentloaded" });
      await expect(page.getByRole("main")).toBeVisible();
      await expect(page.locator("html")).toHaveClass(new RegExp(`\\b${colorScheme}\\b`), {
        timeout: 15_000,
      });

      // Wait for the last entrance on each route so axe measures settled text contrast.
      // The hero marker must exist in both reduced-motion and standard-motion modes.
      const lastEntrance = path === "/"
        ? page.locator("#hero .hero-scroll-indicator")
        : page.locator("main section").filter({
            has: page.getByRole("heading", { name: "Audit Trail" }),
          });
      await expect(lastEntrance).toHaveCSS("opacity", "1", { timeout: 15_000 });

      const results = await new AxeBuilder({ page })
        .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
        .analyze();

      const violations = results.violations.map(({ id, impact, help, nodes }) => ({
        id,
        impact,
        help,
        nodes: nodes.map(({ target, html, failureSummary }) => ({ target, html, failureSummary })),
      }));
      expect(violations).toEqual([]);
    });
  }
}
