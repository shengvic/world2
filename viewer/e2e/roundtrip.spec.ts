// S5-A8, the command-level round trip: an object moved on the page (drag for the position, a typed yaw), the edit file
// the page downloads, `world2 edit` on that file, and `world2 viewer export --edit` on its output. The pose in
// program_after.json must equal the page's preview pose (1 mm, 0.1 deg), and the edited bundle must carry exactly the
// one `edit-<name>-drive-after` track. It runs on SimRoom's bin (object 6), not the box (object 7): the edit stage
// finds no complete edit for any typed pose of the box (0 of 81 on the scan grid), while the bin is complete at 76 of 81.
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test } from "@playwright/test";
import { bundleDir, REPO_ROOT, runDir } from "./paths";

/** The moved object: SimRoom's trash bin (see the header). */
const OBJECT_ID = 6;
/** The drag, in screen pixels, from the centre of the bin's drawn box: it lands near (-1.17, -1.06) m, well inside
 * the region where the edit is complete (all five poses within 0.15 m of it were). */
const DRAG_PX: [number, number] = [-200, -60];
/** The yaw typed after the drag, in degrees. */
const TYPED_YAW_DEG = 37.5;
/** S5-A8: the largest position and rotation difference allowed. */
const MAX_POS_ERROR_M = 0.001;
const MAX_YAW_ERROR_DEG = 0.1;
/** The edit stage's reduced settings, so it runs on the CPU in seconds. */
const EDIT_OVERRIDES = ["renderer=cpu", "image_w=48", "image_h=36", "orbit_views=4", "drive_frames=16", "fps=8"];
/** Child-process limits `[estimate]`; the child is killed (SIGTERM, which `uv run` passes to Python) on expiry. */
const EDIT_TIMEOUT_MS = 180_000;
const EXPORT_TIMEOUT_MS = 60_000;
const TEST_TIMEOUT_MS = 300_000;

interface Pending {
  id: number;
  pos: [number, number];
  yaw_deg: number;
}
interface ProgramObject {
  id: number;
  pose: { pos: [number, number, number]; quat: [number, number, number, number] };
}

/** Run `uv run world2 <args>` in the repo root; fail with its whole output on a timeout or a non-zero exit. */
function runWorld2(label: string, args: string[], timeoutMs: number): void {
  const r = spawnSync("uv", ["run", "world2", ...args], {
    cwd: REPO_ROOT,
    encoding: "utf-8",
    timeout: timeoutMs,
    killSignal: "SIGTERM",
  });
  const output = `--- stdout ---\n${r.stdout}\n--- stderr ---\n${r.stderr}`;
  if (r.error !== undefined) {
    throw new Error(
      `${label}: stopped after the ${timeoutMs / 1000} s timeout or failed to start (${r.error.message})\n${output}`,
    );
  }
  expect(r.status, `${label} exited ${r.status} (signal ${r.signal})\n${output}`).toBe(0);
}

function readObject(programPath: string, id: number): ProgramObject {
  const program = JSON.parse(readFileSync(programPath, "utf-8")) as { objects: ProgramObject[] };
  const found = program.objects.find((o) => o.id === id);
  if (found === undefined) throw new Error(`${programPath} has no object ${id}`);
  return found;
}

/** The full rotation angle between two wxyz quaternions, in degrees: 2 acos(|q1 . q2|). */
function rotationAngleDeg(a: number[], b: number[]): number {
  const dot = Math.abs(a.reduce((s, v, i) => s + v * (b[i] as number), 0));
  return (2 * Math.acos(Math.min(1, dot)) * 180) / Math.PI;
}

test("a bin moved on the page is where world2 edit puts it, and the edited world exports", async ({ page }) => {
  test.setTimeout(TEST_TIMEOUT_MS);
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));

  // 1. drag the bin, type a yaw, press Move, download the edit file into the run folder
  await page.goto("index.html?test=1");
  await page.waitForFunction(() => window.__world2 !== undefined);
  await page.evaluate(() => window.__world2?.ready);
  await page.locator(`#objects button[data-object-id="${OBJECT_ID}"]`).click();
  await expect(page.locator("#edit-move")).toBeEnabled();
  const centre = await page.evaluate((id) => {
    const cs = window.__world2?.boxCornersPx().corners.filter((c) => c.id === id) ?? [];
    return [cs.reduce((s, c) => s + c.px[0], 0) / cs.length, cs.reduce((s, c) => s + c.px[1], 0) / cs.length];
  }, OBJECT_ID);
  const canvas = await page.locator("#canvas").boundingBox();
  if (canvas === null) throw new Error("the canvas is not laid out");
  const [cx, cy] = [canvas.x + (centre[0] as number), canvas.y + (centre[1] as number)];
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  await page.mouse.move(cx + DRAG_PX[0] / 2, cy + DRAG_PX[1] / 2, { steps: 4 });
  await page.mouse.move(cx + DRAG_PX[0], cy + DRAG_PX[1], { steps: 4 });
  await page.mouse.up();
  await page.locator("#edit-yaw").fill(`${TYPED_YAW_DEG}`);
  await page.locator("#edit-move").click();
  const pending = (await page.evaluate(() => window.__world2?.state().pending)) as Pending[];
  expect(pending.map((m) => m.id)).toEqual([OBJECT_ID]);
  const preview = pending[0] as Pending;
  expect(preview.yaw_deg).toBe(TYPED_YAW_DEG);
  expect(preview.pos).not.toEqual([0.9, -1.9]);

  const download = page.waitForEvent("download");
  await page.locator("#edit-export").click();
  const file = await download;
  const editsPath = resolve(runDir(), file.suggestedFilename());
  await file.saveAs(editsPath);
  const name = (JSON.parse(readFileSync(editsPath, "utf-8")) as { name: string }).name;
  expect(`${name}.json`).toBe(file.suggestedFilename());
  expect(errors).toEqual([]);

  // 2. world2 edit on the downloaded file, in a workspace of the run folder
  const ws = resolve(runDir(), "ws");
  const overrides = EDIT_OVERRIDES.flatMap((o) => ["-o", o]);
  runWorld2(
    "world2 edit",
    ["edit", "--scene", "simroom", "--edits", editsPath, "--workspace", ws, ...overrides],
    EDIT_TIMEOUT_MS,
  );

  // 3. program_after.json holds the previewed pose: 1 mm on the floor plane, the program's height, 0.1 deg of yaw
  const editDir = resolve(ws, "artifacts", "edit", "simroom", name);
  const after = readObject(resolve(editDir, "program_after.json"), OBJECT_ID).pose;
  const before = readObject(resolve(bundleDir(), "program.json"), OBJECT_ID).pose;
  expect(Math.hypot(after.pos[0] - preview.pos[0], after.pos[1] - preview.pos[1])).toBeLessThanOrEqual(MAX_POS_ERROR_M);
  expect(Math.abs(after.pos[2] - before.pos[2])).toBeLessThanOrEqual(MAX_POS_ERROR_M);
  const half = (preview.yaw_deg * Math.PI) / 360;
  const yawQuat = [Math.cos(half), 0, 0, Math.sin(half)];
  expect(rotationAngleDeg(yawQuat, after.quat)).toBeLessThanOrEqual(MAX_YAW_ERROR_DEG);

  // 4 and 5. the edited bundle: one track, drive after, the program form "current"; the stage wrote its meta
  expect(existsSync(resolve(editDir, "drive", "after", "meta.json"))).toBe(true);
  const out = resolve(runDir(), "edit-bundle");
  runWorld2(
    "world2 viewer export --edit",
    ["viewer", "export", "--scene", "simroom", "--workspace", ws, "--edit", name, "--out", out, "--data-only"],
    EXPORT_TIMEOUT_MS,
  );
  const bundle = JSON.parse(readFileSync(resolve(out, "bundle.json"), "utf-8")) as {
    source: { edit: { name: string } };
    rollouts: { name: string; program_sha_form: string }[];
  };
  expect(bundle.source.edit.name).toBe(name);
  expect(bundle.rollouts.map((r) => r.name)).toEqual([`edit-${name}-drive-after`]);
  expect(bundle.rollouts[0]?.program_sha_form).toBe("current");
});
