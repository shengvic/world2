// The browser tests' one repo-root helper (I4). A run folder comes only from W2_E2E_DIR, which `make viewer-e2e`
// and `make viewer-e2e-room` create fresh (ruling 16); this helper never makes a folder of its own.
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

/** The repository root (this file is viewer/e2e/paths.ts). */
export const REPO_ROOT = fileURLToPath(new URL("../..", import.meta.url));

/** The run folder of this browser-test run. */
export function runDir(): string {
  const dir = process.env.W2_E2E_DIR;
  if (dir === undefined || dir === "") {
    throw new Error(
      "W2_E2E_DIR is not set: run the browser tests with `make viewer-e2e` (or `make viewer-e2e-room BUNDLE=…`), " +
        "which create a fresh run folder under viewer/.e2e/",
    );
  }
  return dir;
}

/** The bundle under test: W2_BUNDLE (resolved against the repo root), else the run folder's bundle. */
export function bundleDir(): string {
  const bundle = process.env.W2_BUNDLE;
  if (bundle !== undefined && bundle !== "") return resolve(REPO_ROOT, bundle);
  return resolve(runDir(), "bundle");
}

/** The port the before/after bundle is served on (`make viewer-e2e`, Task 10). */
export const PAIR_PORT = 4174;

/** The run folder's before/after bundle (bundle-pair), or null when this run has none (viewer-e2e-room). */
export function pairBundleDir(): string | null {
  if (process.env.W2_BUNDLE !== undefined && process.env.W2_BUNDLE !== "") return null;
  const dir = resolve(runDir(), "bundle-pair");
  return existsSync(resolve(dir, "bundle.json")) ? dir : null;
}
