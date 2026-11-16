// Browser smoke test on a SimRoom bundle (S5-A7 part; `make viewer-e2e`): the page loads with no console error,
// draws the splat (with every overlay switched off, more than 1 % of the canvas differs from the clear colour),
// lists the bundle's objects in order, identifies itself in the header, keeps every request on its own origin,
// shows keyboard focus, and replays: the first rollout is loaded at frame 0 and play advances the frame counter.
import { expect, type Page, test } from "@playwright/test";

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
