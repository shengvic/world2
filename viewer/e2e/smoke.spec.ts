// Browser smoke test on a SimRoom bundle (S5-A7 part; `make viewer-e2e`): the page loads with no console error,
// draws the splat (with every overlay switched off, more than 1 % of the canvas differs from the clear colour),
// lists the bundle's objects in order, identifies itself in the header, keeps every request on its own origin,
// shows keyboard focus, and replays: the first rollout is loaded at frame 0 and play advances the frame counter.
// The bench test opens ?test=1&bench=1&bench_s=2 (bench_s counts only with test=1): the record has every key, is set
// on window.__world2Bench, shows in #bench-result and downloads as bench-<hash[:12]>.json, which parses.
// The edit test (S5-R6, A7 part) drags SimRoom's box, types a pose, and exports: the downloaded file validates
// against the generated schema and is bound to the bundle's program.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { expect, type Page, test } from "@playwright/test";
import validateEdits from "../src/generated/edits.validate.js";

interface BundleView {
  scene: string;
  program_sha: string;
  labels_status: string;
  rollouts_note: string | null;
  splat: { count: number };
  objects: { name: string }[];
}

/**
 * Fraction of canvas pixels that differ from the clear colour by more than 2 in any channel. Only the canvas's own
 * pixels count (fix round 1, measured with no splat drawn): the page elements laid over it (the fps readout, the
 * label layer) are hidden for the screenshot, and the clip is the canvas box rounded inward, because the canvas
 * starts at a fractional y and an element screenshot took in the header's 1 px border as its first row.
 */
async function differingFraction(page: Page): Promise<number> {
  const box = await page.locator("#canvas").boundingBox();
  if (box === null) throw new Error("the canvas is not laid out");
  const [x0, y0] = [Math.ceil(box.x), Math.ceil(box.y)];
  const [x1, y1] = [Math.floor(box.x + box.width), Math.floor(box.y + box.height)];
  const png = await page.screenshot({
    clip: { x: x0, y: y0, width: x1 - x0, height: y1 - y0 },
    style: "#fps, #labels { visibility: hidden !important; }",
  });
  const clear = (await page.locator("#canvas").getAttribute("data-clear-color")) ?? "";
  return page.evaluate(
    async ([b64, rgb]) => {
      const [r0, g0, b0] = rgb.split(",").map(Number) as [number, number, number];
      const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      const bmp = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
      const oc = new OffscreenCanvas(bmp.width, bmp.height);
      const g = oc.getContext("2d");
      if (g === null) throw new Error("no 2d context");
      g.drawImage(bmp, 0, 0);
      const d = g.getImageData(0, 0, bmp.width, bmp.height).data;
      let n = 0;
      for (let i = 0; i < d.length; i += 4) {
        const dr = Math.abs((d[i] as number) - r0);
        const dg = Math.abs((d[i + 1] as number) - g0);
        const db = Math.abs((d[i + 2] as number) - b0);
        if (dr > 2 || dg > 2 || db > 2) n += 1;
      }
      return n / (d.length / 4);
    },
    [png.toString("base64"), clear] as const,
  );
}

test("the SimRoom bundle loads, draws its splat and lists its objects", async ({ page, baseURL }) => {
  const errors: string[] = [];
  const offOrigin: string[] = [];
  const origin = new URL(baseURL ?? "").origin;
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("request", (r) => {
    const u = new URL(r.url());
    if (u.protocol === "data:" || u.protocol === "blob:") return;
    if (u.origin !== origin) offOrigin.push(r.url());
  });

  const bundle = (await (await page.request.get("bundle.json")).json()) as BundleView;
  expect(bundle.scene).toBe("simroom");

  await page.goto("index.html?test=1");
  await page.waitForFunction(() => window.__world2 !== undefined);
  await page.evaluate(() => window.__world2?.ready);
  await expect(page.locator("#error")).toBeHidden();

  // the header identifies what is shown; the Gaussian count is the render backend's, and equals the bundle's
  const state = await page.evaluate(() => window.__world2?.state());
  expect(state?.scene).toBe("simroom");
  expect(state?.program_sha).toBe(bundle.program_sha);
  expect(state?.gaussians).toBe(bundle.splat.count);
  const header = page.locator("#header");
  await expect(header.locator('[data-field="scene"]')).toHaveText("simroom");
  await expect(header.locator('[data-field="hash"]')).toHaveText(`program ${bundle.program_sha.slice(0, 12)}`);
  await expect(header.locator('[data-field="gaussians"]')).toHaveText(
    `${bundle.splat.count.toLocaleString("en")} Gaussians`,
  );
  await expect(header.locator('[data-field="labels"]')).toContainText(bundle.labels_status);
  // the SimRoom bundle always has rollouts, so it has no rollouts note: tests/header.test.ts covers the note
  expect(bundle.rollouts_note).toBeNull();
  await expect(header.locator('[data-field="rollouts-note"]')).toHaveCount(0);

  // the object list: the bundle's names, in order
  await expect(page.locator("#objects .name")).toHaveText(bundle.objects.map((o) => o.name));

  // the splat is drawn: switch every overlay off, then the canvas must not be the clear colour
  for (const id of ["show-boxes", "show-names", "show-room", "show-grid"]) await page.locator(`#${id}`).uncheck();
  await expect.poll(() => differingFraction(page), { timeout: 60_000, intervals: [500] }).toBeGreaterThan(0.01);

  // keyboard focus is visible
  await page.locator("#cam-orbit").focus();
  await page.keyboard.press("Tab");
  const focused = page.locator(":focus");
  await expect(focused).toHaveId("cam-fly");
  const outline = await focused.evaluate((e) => {
    const s = getComputedStyle(e);
    return { style: s.outlineStyle, width: Number.parseFloat(s.outlineWidth) };
  });
  expect(outline.style).not.toBe("none");
  expect(outline.width).toBeGreaterThan(0);

  // replay: the first rollout is loaded at frame 0; pressing play advances the frame counter
  const counter = page.locator("#frame-counter");
  await expect(counter).toHaveText(/^frame 1 \/ \d+$/);
  expect(await page.evaluate(() => window.__world2?.state().frame)).toBe(0);
  await page.locator("#play").click();
  await expect.poll(() => page.evaluate(() => window.__world2?.state().frame ?? 0)).toBeGreaterThan(0);
  await expect(counter).not.toHaveText(/^frame 1 \//);

  expect(offOrigin).toEqual([]);
  expect(errors).toEqual([]);
});

const BENCH_KEYS = [
  "browser",
  "bundle_hash",
  "device_pixel_ratio",
  "duration_s",
  "first_frame_s",
  "gaussians",
  "median_fps",
  "p1_low_fps",
  "schema",
  "webgl_renderer",
  "window",
];

test("bench mode records a short test run, shows it and downloads it", async ({ page, baseURL }) => {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));

  const raw = await (await page.request.get("bundle.json")).body();
  const bundle = JSON.parse(raw.toString("utf-8")) as { splat: { count: number } };
  const hash = createHash("sha256").update(raw).digest("hex");

  const download = page.waitForEvent("download", { timeout: 120_000 });
  await page.goto("index.html?test=1&bench=1&bench_s=2");
  await page.waitForFunction(() => window.__world2 !== undefined);
  await page.evaluate(() => window.__world2?.ready);

  // the canvas is the bench size, drawn at pixel ratio 1
  const size = await page.evaluate(() => {
    const c = document.getElementById("canvas") as HTMLCanvasElement;
    return [c.width, c.height];
  });
  expect(size).toEqual([1280, 720]);

  await expect(page.locator("#bench-result")).toBeVisible({ timeout: 120_000 });
  const record = (await page.evaluate(() => window.__world2Bench)) as unknown as Record<string, unknown>;
  expect(Object.keys(record).sort()).toEqual(BENCH_KEYS);
  expect(record.schema).toBe("world2.viewer-bench/1");
  expect(record.duration_s).toBe(2);
  expect(record.bundle_hash).toBe(hash);
  expect(record.gaussians).toBe(bundle.splat.count);
  expect(record.median_fps as number).toBeGreaterThan(0);
  expect(record.p1_low_fps as number).toBeGreaterThan(0);
  expect(record.first_frame_s as number).toBeGreaterThan(0);
  expect(typeof record.webgl_renderer).toBe("string");
  expect((record.browser as { userAgent: string }).userAgent).toContain("Chrom");
  expect(record.window).toEqual(await page.evaluate(() => ({ innerWidth, innerHeight })));
  expect(record.device_pixel_ratio).toBe(1);
  expect(JSON.parse((await page.locator("#bench-result").textContent()) ?? "")).toEqual(record);

  const file = await download;
  expect(file.suggestedFilename()).toBe(`bench-${hash.slice(0, 12)}.json`);
  const path = await file.path();
  expect(JSON.parse(readFileSync(path, "utf-8"))).toEqual(record);
  expect(new URL(baseURL ?? "").hostname).toBe("127.0.0.1");
  expect(errors).toEqual([]);
});

test("bench_s is ignored without test=1: the run is the full 10 s", async ({ page }) => {
  await page.goto("index.html?bench=1&bench_s=2");
  await page.waitForTimeout(4000);
  await expect(page.locator("#bench-result")).toBeHidden();
  expect(await page.evaluate(() => window.__world2Bench)).toBeUndefined();
});

test("an object moved on the page exports a world2.edits/1 file that validates", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  const bundle = (await (await page.request.get("bundle.json")).json()) as { scene: string; program_sha: string };

  await page.goto("index.html?test=1");
  await page.waitForFunction(() => window.__world2 !== undefined);
  await page.evaluate(() => window.__world2?.ready);
  await expect(page.locator("#edit-notice")).toHaveText("Preview only — not simulated. Apply with `world2 edit`.");
  await expect(page.locator("#edit-export")).toBeDisabled();

  // select the box (object 7) from the list, then drag it on the canvas: one pending move
  await page.locator('#objects button[data-object-id="7"]').click();
  await expect(page.locator("#edit-move")).toBeEnabled();
  const centre = await page.evaluate(() => {
    const cs = window.__world2?.boxCornersPx().corners.filter((c) => c.id === 7) ?? [];
    return [cs.reduce((s, c) => s + c.px[0], 0) / cs.length, cs.reduce((s, c) => s + c.px[1], 0) / cs.length];
  });
  const box = await page.locator("#canvas").boundingBox();
  if (box === null) throw new Error("the canvas is not laid out");
  const [cx, cy] = [box.x + (centre[0] as number), box.y + (centre[1] as number)];
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  await page.mouse.move(cx + 20, cy + 5, { steps: 4 });
  await page.mouse.move(cx + 40, cy + 10, { steps: 4 });
  await page.mouse.up();
  const dragged = (await page.evaluate(() => window.__world2?.state().pending)) as { id: number; pos: number[] }[];
  expect(dragged.map((m) => m.id)).toEqual([7]);
  expect(dragged[0]?.pos).not.toEqual([-0.5, 1.5]);

  // typed values replace the dragged move
  await page.locator("#edit-x").fill("0.3");
  await page.locator("#edit-y").fill("1.2");
  await page.locator("#edit-yaw").fill("37.5");
  await page.locator("#edit-move").click();
  expect(await page.evaluate(() => window.__world2?.state().pending)).toEqual([
    { id: 7, pos: [0.3, 1.2], yaw_deg: 37.5 },
  ]);
  await expect(page.locator("#edit-pending li")).toHaveCount(1);

  const download = page.waitForEvent("download");
  await page.locator("#edit-export").click();
  const file = await download;
  expect(file.suggestedFilename()).toMatch(/^viewer-\d{8}-\d{4}\.json$/);
  const doc = JSON.parse(readFileSync(await file.path(), "utf-8")) as Record<string, unknown>;
  expect(validateEdits(doc), JSON.stringify(validateEdits.errors)).toBe(true);
  expect(Object.keys(doc).sort()).toEqual(["base_program_sha", "name", "ops", "scene", "schema"]);
  expect(doc.base_program_sha).toBe(bundle.program_sha);
  expect(doc.scene).toBe(bundle.scene);
  expect(`${doc.name as string}.json`).toBe(file.suggestedFilename());
  expect(doc.ops).toEqual([{ op: "move", id: 7, by: null, to: { pos: [0.3, 1.2], yaw_deg: 37.5, quat: null } }]);
  expect(errors).toEqual([]);
});
