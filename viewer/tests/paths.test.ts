// The browser tests' one repo-root helper (e2e/paths.ts): a run folder comes only from W2_E2E_DIR, which the make
// targets create fresh; the helper never makes one of its own.
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { bundleDir, REPO_ROOT, runDir } from "../e2e/paths";

const KEYS = ["W2_E2E_DIR", "W2_BUNDLE"] as const;
let saved: Record<string, string | undefined> = {};

beforeEach(() => {
  saved = Object.fromEntries(KEYS.map((k) => [k, process.env[k]]));
  for (const k of KEYS) delete process.env[k];
});

afterEach(() => {
  for (const k of KEYS) {
    const v = saved[k];
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
});

describe("runDir", () => {
  it("throws a clear error when W2_E2E_DIR is unset", () => {
    expect(() => runDir()).toThrow(/W2_E2E_DIR is not set.*make viewer-e2e/);
  });

  it("returns W2_E2E_DIR when it is set", () => {
    process.env.W2_E2E_DIR = "/somewhere/viewer/.e2e/run-abc123";
    expect(runDir()).toBe("/somewhere/viewer/.e2e/run-abc123");
  });
});

describe("bundleDir", () => {
  it("is the run folder's bundle by default", () => {
    process.env.W2_E2E_DIR = "/somewhere/run-1";
    expect(bundleDir()).toBe("/somewhere/run-1/bundle");
  });

  it("resolves W2_BUNDLE against the repo root", () => {
    process.env.W2_BUNDLE = "out/viewer/mipnerf360_room";
    expect(bundleDir()).toBe(`${REPO_ROOT.replace(/\/$/, "")}/out/viewer/mipnerf360_room`);
    // the repo root is two folders above viewer/tests/ too (not viewer/ itself)
    expect(REPO_ROOT).toBe(fileURLToPath(new URL("../../", import.meta.url)));
  });
});
