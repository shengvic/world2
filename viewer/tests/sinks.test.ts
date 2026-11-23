// The HTML-sink lint (S5 §5.4 "Safety", B-M8): it finds a sink written with brackets or split over lines, and the
// unsafe HTML parsers, and names the file and line; clean text passes.
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";

const SCRIPT = fileURLToPath(new URL("../scripts/check-no-html-sinks.mjs", import.meta.url));
const dirs: string[] = [];

function lint(files: Record<string, string>): { status: number | null; out: string } {
  const dir = mkdtempSync(join(tmpdir(), "sinks-"));
  dirs.push(dir);
  for (const [name, text] of Object.entries(files)) writeFileSync(join(dir, name), text);
  const opts = { encoding: "utf-8", cwd: dir, timeout: 30_000, killSignal: "SIGTERM" } as const;
  const done = spawnSync(process.execPath, [SCRIPT, dir], opts);
  return { status: done.status, out: `${done.stdout}${done.stderr}` };
}

afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

describe("check-no-html-sinks", () => {
  it("passes clean text", () => {
    expect(lint({ "a.ts": 'el.textContent = "<b>name</b>";\n' }).status).toBe(0);
  });

  it("finds bracket access, also split over lines, by file and line", () => {
    const r = lint({ "a.ts": 'const x = 1;\nel[\n  "innerHTML"\n] = name;\n', "b.ts": "el['outerHTML'] = name;\n" });
    expect(r.status).toBe(1);
    expect(r.out).toMatch(/a\.ts:2/);
    expect(r.out).toMatch(/b\.ts:1/);
  });

  it("finds setHTMLUnsafe and parseHTMLUnsafe", () => {
    const r = lint({ "c.ts": "x;\nel.setHTMLUnsafe(name);\n", "d.ts": "Document.parseHTMLUnsafe(name);\n" });
    expect(r.status).toBe(1);
    expect(r.out).toMatch(/c\.ts:2/);
    expect(r.out).toMatch(/d\.ts:1/);
  });
});
