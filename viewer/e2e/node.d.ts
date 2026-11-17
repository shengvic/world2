// The few Node APIs the browser-test helpers use. The viewer installs no @types/node (no new package, ruling 8);
// these declarations cover exactly what e2e/paths.ts, playwright.config.ts and the tests call.
declare const process: { env: Record<string, string | undefined>; execPath: string };

declare module "node:url" {
  export function fileURLToPath(url: string | URL): string;
}

declare module "node:path" {
  export function resolve(...paths: string[]): string;
  export function join(...paths: string[]): string;
}

declare module "node:os" {
  /** tests/sinks.test.ts lints files it writes in a temporary folder. */
  export function tmpdir(): string;
}

declare module "node:fs" {
  export function readFileSync(path: string, encoding: "utf-8"): string;
  export function existsSync(path: string): boolean;
  /** tests/edit.test.ts writes its goldens with it, under UPDATE_GOLDEN=1 only. */
  export function writeFileSync(path: string, data: string): void;
  export function mkdtempSync(prefix: string): string;
  export function rmSync(path: string, options: { recursive: true; force: true }): void;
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
