// S5-A9, the geometry check on what is drawn (ruling 20): in the robot camera, the box corners the viewer draws
// (the LineSegments' real vertices, through matrixWorld and the active camera, in the recorded camera's pixels) must
// land within 2 px of `Camera.project` of the program box at the recorded pose, on 5 distinct frames of the first
// rollout. The deliberate `offset-5cm` overlay fault must break the same comparison (> 2 px), so the check can fail.
// `make viewer-e2e` runs it on the SimRoom bundle (conventions); `make viewer-e2e-room BUNDLE=…` on the room bundle.
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, type Page, test } from "@playwright/test";
import { bundleDir, REPO_ROOT, runDir } from "./paths";

/** S5-A9: the largest corner error allowed, in recorded-camera pixels. */
const MAX_ERROR_PX = 2;
const FRAMES = 5;

interface ExpectedCorner {
  id: number;
  k: number;
  px: [number, number];
  depth: number;
}

interface CornersReport {
  rollout: string;
  frames: { frame: number; camera: { w: number; h: number }; corners: ExpectedCorner[] }[];
  excluded: { frame: number; id: number; k: number; reason: string }[];
}

let report: CornersReport;

test.beforeAll(() => {
  const bundle = bundleDir();
  const meta = JSON.parse(readFileSync(resolve(bundle, "bundle.json"), "utf-8")) as { rollouts: { name: string }[] };
  const first = meta.rollouts[0];
  if (first === undefined) throw new Error(`${bundle} has no rollout to check`);
  const out = resolve(runDir(), "corners.json");
  const args = ["run", "world2", "viewer", "corners", "--bundle", bundle, "--rollout", first.name];
  execFileSync("uv", [...args, "--frames", `${FRAMES}`, "--out", out], { cwd: REPO_ROOT, stdio: "inherit" });
  report = JSON.parse(readFileSync(out, "utf-8")) as CornersReport;
});

/** Per frame: [compared corners, largest error in px]; a corner the viewer does not report counts as a failure. */
async function compare(page: Page): Promise<{ frame: number; n: number; max: number }[]> {
  const out: { frame: number; n: number; max: number }[] = [];
  for (const f of report.frames) {
    const drawn = await page.evaluate(async (frame) => {
      const hook = window.__world2;
      if (hook === undefined) throw new Error("no test hook");
      await hook.seek(frame);
      return hook.boxCornersPx();
    }, f.frame);
    expect(drawn.frame).toBe(f.frame);
    const at = new Map(drawn.corners.map((c) => [`${c.id}/${c.k}`, c]));
    let max = 0;
    for (const c of f.corners) {
      const d = at.get(`${c.id}/${c.k}`);
      if (d === undefined) throw new Error(`frame ${f.frame}: the viewer draws no corner ${c.k} of object ${c.id}`);
      expect(d.depth).toBeGreaterThan(0);
      max = Math.max(max, Math.hypot(d.px[0] - c.px[0], d.px[1] - c.px[1]));
    }
    out.push({ frame: f.frame, n: f.corners.length, max });
  }
  return out;
}

test("drawn box corners match Camera.project within 2 px on 5 frames; the offset-5cm fault fails", async ({
  page,
}, testInfo) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("index.html?test=1");
  await page.waitForFunction(() => window.__world2 !== undefined);
  await page.evaluate(() => window.__world2?.ready);
  await expect(page.locator("#error")).toBeHidden();
  await expect.poll(() => page.evaluate(() => window.__world2?.state().rollout)).toBe(report.rollout);

  await page.locator("#cam-robot").click();
  expect(await page.evaluate(() => window.__world2?.state().camera)).toBe("robot");

  const frames = report.frames.map((f) => f.frame);
  expect(frames).toHaveLength(FRAMES);
  expect(new Set(frames).size).toBe(FRAMES);

  const good = await compare(page);
  await testInfo.attach("corners-excluded.json", {
    body: JSON.stringify(report.excluded, null, 2),
    contentType: "application/json",
  });
  await testInfo.attach("corners-errors.json", {
    body: JSON.stringify(good, null, 2),
    contentType: "application/json",
  });
  for (const g of good) {
    expect(g.n, `frame ${g.frame} compares no corner`).toBeGreaterThan(0);
    expect(g.max, `frame ${g.frame}`).toBeLessThanOrEqual(MAX_ERROR_PX);
  }
  console.log(`corner error per frame (px): ${good.map((g) => `${g.frame}: ${g.max.toExponential(3)}`).join(", ")}`);

  // the negative case: every overlay moved +5 cm along world x must exceed the threshold
  await page.evaluate(() => window.__world2?.setOverlayFault("offset-5cm"));
  const bad = await compare(page);
  const worst = Math.max(...bad.map((b) => b.max));
  console.log(`offset-5cm fault: largest corner error ${worst.toFixed(2)} px`);
  await testInfo.attach("corners-fault.json", { body: JSON.stringify(bad, null, 2), contentType: "application/json" });
  expect(worst).toBeGreaterThan(MAX_ERROR_PX);
  await page.evaluate(() => window.__world2?.setOverlayFault(null));

  expect(errors).toEqual([]);
});
