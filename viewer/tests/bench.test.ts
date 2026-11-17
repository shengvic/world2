// Bench mode (S5-R7): the URL switches, the frame statistics, the orbit, the record's keys and the file name.
import { describe, expect, it } from "vitest";
import {
  BENCH_SCHEMA,
  BenchRun,
  benchFileName,
  benchParams,
  browserInfo,
  buildRecord,
  orbitAzimuth,
  summarize,
  webglRenderer,
} from "../src/bench";

const BASE = "http://127.0.0.1:8080/index.html";

describe("benchParams", () => {
  it("is off without bench=1", () => {
    expect(benchParams(BASE).on).toBe(false);
    expect(benchParams(`${BASE}?bench=0`).on).toBe(false);
  });
  it("runs 10 s by default", () => {
    expect(benchParams(`${BASE}?bench=1`)).toEqual({ on: true, durationS: 10 });
  });
  it("ignores bench_s unless test=1 is also present (a recorded run is always 10 s)", () => {
    expect(benchParams(`${BASE}?bench=1&bench_s=2`).durationS).toBe(10);
    expect(benchParams(`${BASE}?test=1&bench=1&bench_s=2`).durationS).toBe(2);
  });
  it("ignores a bad bench_s even in test mode", () => {
    for (const bad of ["0", "-3", "abc", ""]) {
      expect(benchParams(`${BASE}?test=1&bench=1&bench_s=${bad}`).durationS).toBe(10);
    }
  });
});

describe("summarize", () => {
  it("takes the median frame and the slowest 1 %", () => {
    const ms = [...Array(98).fill(10), 40, 50];
    const s = summarize(ms);
    expect(s.median_fps).toBeCloseTo(100, 6);
    expect(s.p1_low_fps).toBeCloseTo(1000 / 40, 6);
  });
  it("a stalled run reads 0, not fast", () => {
    expect(summarize([])).toEqual({ median_fps: 0, p1_low_fps: 0 });
  });
});

describe("orbitAzimuth", () => {
  it("makes one full turn over the run and holds the end", () => {
    expect(orbitAzimuth(1, 0, 10)).toBeCloseTo(1, 12);
    expect(orbitAzimuth(1, 5, 10)).toBeCloseTo(1 + Math.PI, 12);
    expect(orbitAzimuth(1, 10, 10)).toBeCloseTo(1 + 2 * Math.PI, 12);
    expect(orbitAzimuth(1, 99, 10)).toBeCloseTo(1 + 2 * Math.PI, 12);
  });
});

describe("BenchRun", () => {
  it("starts on the first tick, then collects one duration per tick until the run is over", () => {
    const run = new BenchRun(1);
    expect(run.tick(5000)).toBe(0);
    expect(run.done).toBe(false);
    expect(run.tick(5500)).toBeCloseTo(0.5, 12);
    expect(run.done).toBe(false);
    expect(run.tick(6000)).toBeCloseTo(1, 12);
    expect(run.done).toBe(true);
    expect(run.frameMs).toEqual([500, 500]);
  });
});

describe("the record", () => {
  const inputs = {
    durationS: 10,
    frameMs: [16, 17, 16],
    firstFrameS: 1.5,
    gaussians: 1000,
    bundleHash: "ab".repeat(32),
    browser: { userAgent: "UA" },
    webglRenderer: "GPU",
    window: { innerWidth: 1280, innerHeight: 720 },
    devicePixelRatio: 1,
  };
  it("has every key of world2.viewer-bench/1", () => {
    const r = buildRecord(inputs);
    expect(Object.keys(r).sort()).toEqual(
      [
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
      ].sort(),
    );
    expect(r.schema).toBe(BENCH_SCHEMA);
    expect(r.duration_s).toBe(10);
  });
  it("names the file after the first 12 characters of the bundle hash", () => {
    expect(benchFileName("0123456789abcdef".repeat(4))).toBe("bench-0123456789ab.json");
  });
  it("keeps the brands of userAgentData where there are some", () => {
    expect(browserInfo({ userAgent: "UA" })).toEqual({ userAgent: "UA" });
    const brands = [{ brand: "Chromium", version: "140" }];
    expect(browserInfo({ userAgent: "UA", userAgentData: { brands } })).toEqual({ userAgent: "UA", brands });
  });
});

describe("webglRenderer", () => {
  const gl = (ext: boolean) => ({
    RENDERER: 7937,
    getExtension: () => (ext ? { UNMASKED_RENDERER_WEBGL: 37446 } : null),
    getParameter: (p: number) => (p === 37446 ? "Unmasked GPU" : "Masked"),
  });
  it("prefers the unmasked renderer, else RENDERER", () => {
    expect(webglRenderer(gl(true))).toBe("Unmasked GPU");
    expect(webglRenderer(gl(false))).toBe("Masked");
  });
});

describe("summarize with fewer than two frames (B-M6)", () => {
  it("gives zeros for one frame or none, not a figure from a single duration", () => {
    expect(summarize([16])).toEqual({ median_fps: 0, p1_low_fps: 0 });
    expect(summarize([])).toEqual({ median_fps: 0, p1_low_fps: 0 });
  });
});
