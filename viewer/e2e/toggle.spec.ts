// The before/after toggle (S5 Task 10, ruling 7) on the run's `--edit viewer-site --with-before` SimRoom bundle,
// served on its own port by `make viewer-e2e`: the page opens the after world, toggles to before and back in
// place, the test hook and the header report the world shown and its program hash, a drive clip follows to the
// other world's drive clip at the same frame, and the console has no error. Editing is disabled in both worlds, so
// the edit-file input is too. The clip is shown when the track has media; whether this Chromium decodes H.264 is
// not asserted (a build without the codec shows a note instead, with no console error).
import { expect, test } from "@playwright/test";
import { PAIR_PORT, pairBundleDir } from "./paths";

interface WorldView {
  program_sha: string;
}
interface PairView {
  program_sha: string;
  edit_enabled: boolean;
  worlds: { before: WorldView & { rollouts: { name: string; origin: string }[] }; after: WorldView } | null;
  rollouts: { name: string; origin: string; media: string | null }[];
}

const PAIR = `http://127.0.0.1:${PAIR_PORT}/`;

test("the before/after bundle toggles worlds in place", async ({ page }) => {
  // not a skip: `make viewer-e2e` always builds the pair, so a run without it is a broken run
  expect(pairBundleDir(), "this run has no bundle-pair: run the browser tests with `make viewer-e2e`").not.toBeNull();
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));

  const bundle = (await (await page.request.get(`${PAIR}bundle.json`)).json()) as PairView;
  expect(bundle.worlds).not.toBeNull();
  const worlds = bundle.worlds as NonNullable<PairView["worlds"]>;
  expect(worlds.after.program_sha).toBe(bundle.program_sha);
  expect(worlds.before.program_sha).not.toBe(worlds.after.program_sha);
  expect(bundle.edit_enabled).toBe(false);
  const driveAfter = bundle.rollouts.find((r) => r.origin === "edit-drive-after");
  const driveBefore = worlds.before.rollouts.find((r) => r.origin === "edit-drive-before");
  expect(driveAfter?.media).toMatch(/\.mp4$/);
  expect(driveBefore).toBeDefined();

  await page.goto(`${PAIR}index.html?test=1`);
  await page.waitForFunction(() => window.__world2 !== undefined);
  await page.evaluate(() => window.__world2?.ready);
  const state = () => page.evaluate(() => window.__world2?.state());
  const header = page.locator("#header");

  // the page opens the after world, on its first track (the drive clip), with the clip panel shown
  expect(await state()).toMatchObject({ world: "after", program_sha: worlds.after.program_sha, frame: 0 });
  await expect(page.locator("#worlds")).toBeVisible();
  await expect(page.locator("#world-after")).toHaveAttribute("aria-pressed", "true");
  await expect(header.locator('[data-field="world"]')).toHaveText("after the edit");
  await expect(header.locator('[data-field="hash"]')).toHaveText(`program ${worlds.after.program_sha.slice(0, 12)}`);
  expect((await state())?.rollout).toBe(driveAfter?.name);
  await expect(page.locator("#clip")).toBeVisible();
  await expect(page.locator("#edit-file")).toBeDisabled();

  // at frame 5 of the after drive, the toggle shows the before world on its drive clip at frame 5
  await page.evaluate(() => window.__world2?.seek(5));
  const gaussiansAfter = (await state())?.gaussians;
  const loadsAtStart = (await state())?.piece_loads ?? 0;
  await page.locator("#world-before").click();
  await expect.poll(async () => (await state())?.world).toBe("before");
  expect(await state()).toMatchObject({
    program_sha: worlds.before.program_sha,
    rollout: driveBefore?.name,
    frame: 5,
  });
  await expect(page.locator("#world-before")).toHaveAttribute("aria-pressed", "true");
  await expect(header.locator('[data-field="world"]')).toHaveText("before the edit");
  await expect(header.locator('[data-field="hash"]')).toHaveText(`program ${worlds.before.program_sha.slice(0, 12)}`);
  await expect(page.locator("#rollout")).toHaveValue(driveBefore?.name ?? "");
  // only the pieces whose file differs are loaded (B-M9): before/obj_6 and before/obj_7; the background stays
  expect((await state())?.piece_loads).toBe(loadsAtStart + 2);

  // and back: the after world, as it was
  await page.locator("#world-after").click();
  await expect.poll(async () => (await state())?.world).toBe("after");
  expect(await state()).toMatchObject({
    program_sha: worlds.after.program_sha,
    rollout: driveAfter?.name,
    frame: 5,
    gaussians: gaussiansAfter,
  });
  expect((await state())?.piece_loads).toBe(loadsAtStart + 3); // obj_7 of the after world again

  expect(errors).toEqual([]);
});

test("a piece that fails to load leaves the world shown as it was (B-I1)", async ({ page }) => {
  expect(pairBundleDir(), "this run has no bundle-pair: run the browser tests with `make viewer-e2e`").not.toBeNull();
  const pageErrors: string[] = [];
  page.on("pageerror", (e) => pageErrors.push(String(e)));
  await page.goto(`${PAIR}index.html?test=1`);
  await page.waitForFunction(() => window.__world2 !== undefined);
  await page.evaluate(() => window.__world2?.ready);
  const state = () => page.evaluate(() => window.__world2?.state());
  const shown = await state();
  expect(shown?.world).toBe("after");

  // the before world's own obj_7 piece cannot be fetched: the toggle fails, names the file and keeps the after world
  await page.route("**/before/pieces/obj_7.ply", (route) => route.abort());
  await page.locator("#world-before").click();
  await expect(page.locator("#error")).toContainText("before/pieces/obj_7.ply");
  expect(await state()).toMatchObject({
    world: "after",
    program_sha: shown?.program_sha,
    rollout: shown?.rollout,
    gaussians: shown?.gaussians,
  });
  await expect(page.locator("#world-after")).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("#world-before")).toBeEnabled();
  await expect(page.locator("#rollout")).toBeEnabled();

  // once the file can be fetched again, the same toggle works
  await page.unroute("**/before/pieces/obj_7.ply");
  await page.locator("#world-before").click();
  await expect.poll(async () => (await state())?.world).toBe("before");
  expect(pageErrors).toEqual([]);
});
