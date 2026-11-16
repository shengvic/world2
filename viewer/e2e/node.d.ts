// The few Node APIs the browser-test helpers use. The viewer installs no @types/node (no new package, ruling 8);
// these declarations cover exactly what e2e/paths.ts, playwright.config.ts and the tests call.
declare const process: { env: Record<string, string | undefined> };

declare module "node:url" {
  export function fileURLToPath(url: string | URL): string;
}

declare module "node:path" {
  export function resolve(...paths: string[]): string;
}

declare module "node:fs" {
  export function readFileSync(path: string, encoding: "utf-8"): string;
  export function existsSync(path: string): boolean;
  /** tests/edit.test.ts writes its goldens with it, under UPDATE_GOLDEN=1 only. */
  export function writeFileSync(path: string, data: string): void;
}

declare module "node:child_process" {
  /** What e2e/roundtrip.spec.ts reads of a finished (or killed) command. */
  export interface SpawnSyncResult {
    status: number | null;
    signal: string | null;
    stdout: string;
    stderr: string;
    error?: Error;
  }
  export function spawnSync(
    file: string,
    args: readonly string[],
    options: { cwd: string; encoding: "utf-8"; timeout: number; killSignal: "SIGTERM" },
  ): SpawnSyncResult;
  export function execFileSync(
    file: string,
    args: readonly string[],
    options: { cwd: string; stdio?: "inherit" | "pipe" },
  ): unknown;
}

declare module "node:crypto" {
  export function createHash(algorithm: "sha256"): {
    update(data: Uint8Array): { digest(encoding: "hex"): string };
  };
}
