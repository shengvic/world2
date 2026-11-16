// Bench mode (S5-R7, S5-A10; plan ruling 27). `?bench=1` runs a fixed 10 s orbit at 1280 x 720 CSS pixels with the
// device pixel ratio forced to 1 (main.ts sets both), and ends in one record, `world2.viewer-bench/1`:
// set on `window.__world2Bench`, shown in `#bench-result`, and offered as the download `bench-<hash[:12]>.json`.
// `world2 viewer bench-record` merges that file with the machine and the bundle's sizes into docs/results/viewer.json.
// `bench_s=<n>` shortens the run only together with `test=1` (the smoke test); a recorded run is always 10 s.

export const BENCH_SCHEMA = "world2.viewer-bench/1";
export const BENCH_SECONDS = 10;
/** The bench canvas, in CSS pixels (A10: 1280 x 720). */
export const BENCH_WIDTH = 1280;
export const BENCH_HEIGHT = 720;

export interface BenchParams {
  on: boolean;
  durationS: number;
}

/** `?bench=1`; `bench_s` (a positive number) counts only when `test=1` is also present. */
export function benchParams(href: string): BenchParams {
  const q = new URL(href).searchParams;
  if (q.get("bench") !== "1") return { on: false, durationS: BENCH_SECONDS };
  const s = Number(q.get("bench_s"));
  const shortened = q.get("test") === "1" && q.has("bench_s") && Number.isFinite(s) && s > 0;
  return { on: true, durationS: shortened ? s : BENCH_SECONDS };
}

export interface BenchSummary {
  median_fps: number;
  p1_low_fps: number;
}

/** Nearest-rank percentile (0..100) of a non-empty list. */
function percentile(sorted: number[], p: number): number {
  const rank = Math.max(1, Math.ceil((p / 100) * sorted.length));
  return sorted[Math.min(sorted.length, rank) - 1] as number;
}

/** Frame rates from frame durations in ms: the median frame, and the slowest 1 % of frames (their 99th-percentile
 * duration). Fewer than two frames give 0, so a stalled run cannot look fast. */
export function summarize(frameMs: readonly number[]): BenchSummary {
  const ms = frameMs.filter((d) => d > 0).sort((a, b) => a - b);
  if (ms.length === 0) return { median_fps: 0, p1_low_fps: 0 };
  return { median_fps: 1000 / percentile(ms, 50), p1_low_fps: 1000 / percentile(ms, 99) };
}

/** The orbit: one full turn over the run, from the start azimuth. `elapsedS` beyond the run holds the last angle. */
export function orbitAzimuth(startRad: number, elapsedS: number, durationS: number): number {
  return startRad + 2 * Math.PI * (Math.min(Math.max(elapsedS, 0), durationS) / durationS);
}

/** Collects frame durations over the run. The first tick starts the clock; later ticks add one duration each. */
export class BenchRun {
  readonly durationS: number;
  readonly frameMs: number[] = [];
  private startMs: number | null = null;
  private lastMs = 0;

  constructor(durationS: number) {
    this.durationS = durationS;
  }

  /** Seconds since the first tick (0 on it). */
  tick(nowMs: number): number {
    if (this.startMs === null) {
      this.startMs = nowMs;
    } else {
      this.frameMs.push(nowMs - this.lastMs);
    }
    this.lastMs = nowMs;
    return (nowMs - this.startMs) / 1000;
  }

  get done(): boolean {
    return this.startMs !== null && (this.lastMs - this.startMs) / 1000 >= this.durationS;
  }
}

export interface BrowserInfo {
  userAgent: string;
  brands?: { brand: string; version: string }[];
}

/** The browser: `userAgent`, plus the `userAgentData` brands (with versions) where the browser has them. */
export function browserInfo(nav: {
  userAgent: string;
  userAgentData?: { brands?: { brand: string; version: string }[] };
}): BrowserInfo {
  const brands = nav.userAgentData?.brands?.map((b) => ({ brand: b.brand, version: b.version }));
  return brands !== undefined && brands.length > 0
    ? { userAgent: nav.userAgent, brands }
    : { userAgent: nav.userAgent };
}

interface GlLike {
  RENDERER: number;
  getExtension(name: string): { UNMASKED_RENDERER_WEBGL: number } | null;
  getParameter(p: number): unknown;
}

/** `UNMASKED_RENDERER_WEBGL` when the browser offers it, else `RENDERER`. */
export function webglRenderer(gl: GlLike): string {
  const ext = gl.getExtension("WEBGL_debug_renderer_info");
  const value = ext !== null ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  return typeof value === "string" && value !== "" ? value : String(gl.getParameter(gl.RENDERER));
}

export interface BenchRecord extends BenchSummary {
  schema: typeof BENCH_SCHEMA;
  /** The run length actually used; 10 for a recorded run. */
  duration_s: number;
  first_frame_s: number;
  gaussians: number;
  /** SHA-256 of the served bundle.json. */
  bundle_hash: string;
  browser: BrowserInfo;
  webgl_renderer: string;
  window: { innerWidth: number; innerHeight: number };
  device_pixel_ratio: number;
}

export interface BenchInputs {
  durationS: number;
  frameMs: readonly number[];
  firstFrameS: number;
  gaussians: number;
  bundleHash: string;
  browser: BrowserInfo;
  webglRenderer: string;
  window: { innerWidth: number; innerHeight: number };
  devicePixelRatio: number;
}

export function buildRecord(i: BenchInputs): BenchRecord {
  return {
    schema: BENCH_SCHEMA,
    duration_s: i.durationS,
    ...summarize(i.frameMs),
    first_frame_s: i.firstFrameS,
    gaussians: i.gaussians,
    bundle_hash: i.bundleHash,
    browser: i.browser,
    webgl_renderer: i.webglRenderer,
    window: { innerWidth: i.window.innerWidth, innerHeight: i.window.innerHeight },
    device_pixel_ratio: i.devicePixelRatio,
  };
}

export function benchFileName(bundleHash: string): string {
  return `bench-${bundleHash.slice(0, 12)}.json`;
}

/** SHA-256 (hex) of the bytes. `crypto.subtle` exists on 127.0.0.1 (a secure context), the only place the viewer is served. */
export async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

declare global {
  interface Window {
    __world2Bench?: BenchRecord;
  }
}

/** Publish the record: `window.__world2Bench`, the `#bench-result` text and the downloaded file. */
export function publishRecord(doc: Document, win: Window, out: HTMLElement, record: BenchRecord): void {
  const text = JSON.stringify(record, null, 2);
  win.__world2Bench = record;
  out.textContent = text;
  out.hidden = false;
  const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const a = doc.createElement("a");
  a.href = url;
  a.download = benchFileName(record.bundle_hash);
  doc.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
