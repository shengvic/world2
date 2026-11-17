// Two quick rollout changes (S5 final review B-I1, deferred 137) on the SimRoom bundle of `make viewer-e2e`: the
// track of the earlier choice is held back until the later one has loaded, and the page still ends on the later one.
import { expect, test } from "@playwright/test";

interface BundleView {
  rollouts: { name: string; file: string }[];
}

test("two quick rollout changes end on the last one", async ({ page }) => {
  const bundle = (await (await page.request.get("bundle.json")).json()) as BundleView;
  expect(bundle.rollouts.length, "the SimRoom bundle has two rollouts").toBeGreaterThanOrEqual(2);
  const [first, second] = bundle.rollouts as [BundleView["rollouts"][0], BundleView["rollouts"][0]];

  await page.goto("index.html?test=1");
  await page.waitForFunction(() => window.__world2 !== undefined);
  await page.evaluate(() => window.__world2?.ready);
  const state = () => page.evaluate(() => window.__world2?.state());
  expect((await state())?.rollout).toBe(first.name);

  // the second rollout's track is held; while it waits, the first is chosen again and loads at once
  let release: () => void = () => undefined;
  const held = new Promise<void>((r) => {
    release = r;
  });
  await page.route(`**/${second.file}`, async (route) => {
    await held;
    await route.continue();
  });
  const secondDone = page.waitForEvent("requestfinished", (r) => r.url().endsWith(second.file));
  await page.locator("#rollout").selectOption(second.name);
  await page.locator("#rollout").selectOption(first.name);
  await expect(page.locator("#rollout")).toHaveValue(first.name);
  release();
  await secondDone;
  // let the late track reach the page (a parse and two frames) before reading what it shows
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  await page.evaluate(() => new Promise((r) => setTimeout(r, 200)));
  expect((await state())?.rollout).toBe(first.name);
  await expect(page.locator("#rollout")).toHaveValue(first.name);
  await expect(page.locator("#error")).toBeHidden();
});
