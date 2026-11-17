// Browser tests (S5-A7 part): one headless Chromium drawing WebGL in software, against a bundle served on loopback
// by `world2 viewer serve`. Run them with `make viewer-e2e` (SimRoom) or `make viewer-e2e-room BUNDLE=…`, which
// make the run folder and set W2_E2E_DIR (ruling 16). `make viewer-e2e` also serves the run's before/after bundle
// (bundle-pair, Task 10) on a second port for the toggle test. Unit tests live in tests/ and run under Vitest.
import { defineConfig } from "@playwright/test";
import { bundleDir, PAIR_PORT, pairBundleDir, REPO_ROOT } from "./e2e/paths";

const PORT = 4173;
const serve = (dir: string, port: number) => ({
  command: `uv run world2 viewer serve --dir ${dir} --port ${port}`,
  cwd: REPO_ROOT,
  url: `http://127.0.0.1:${port}/bundle.json`,
  reuseExistingServer: false,
  timeout: 60_000,
  stdout: "ignore" as const,
  stderr: "pipe" as const,
});
const pair = pairBundleDir();

export default defineConfig({
  testDir: "e2e",
  testMatch: "**/*.spec.ts",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  forbidOnly: true,
  reporter: [["list"]],
  timeout: 120_000,
  use: {
    baseURL: `http://127.0.0.1:${PORT}/`,
    browserName: "chromium",
    headless: true,
    viewport: { width: 960, height: 600 },
    deviceScaleFactor: 1,
    launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  },
  webServer: [serve(bundleDir(), PORT), ...(pair === null ? [] : [serve(pair, PAIR_PORT)])],
});
