// The replay clock and its keys (S5-R4): play runs the time forward at the chosen speed and stops on the last frame;
// steps, Home and End land exactly on frame times; Space, ←/→, Home/End and [ / ] map to those actions.
import { describe, expect, it } from "vitest";
import { blockedFrames, keyAction, Playback, SPEEDS } from "../src/replay/timeline";

const T = [0, 0.125, 0.25, 0.375, 0.5];

describe("playback clock", () => {
  it("starts paused on frame 0 and plays forward at the chosen speed", () => {
    const p = new Playback(T);
    expect([p.playing, p.frame(), p.tau]).toEqual([false, 0, 0]);
    p.tick(1);
    expect(p.tau).toBe(0); // paused: time stands still
    p.toggle();
    p.tick(0.2);
    expect(p.frame()).toBe(1);
    p.faster();
    expect(p.speed).toBe(SPEEDS[SPEEDS.indexOf(1) + 1]);
    p.tick(0.05);
    expect(p.tau).toBeCloseTo(0.2 + 0.05 * (p.speed as number), 12);
  });

  it("stops on the last frame and plays again from the start", () => {
    const p = new Playback(T);
    p.toggle();
    p.tick(10);
    expect([p.playing, p.frame(), p.tau]).toEqual([false, 4, 0.5]);
    p.toggle();
    expect([p.playing, p.tau]).toEqual([true, 0]);
  });

  it("steps, seeks, Home and End land on frame times and pause", () => {
    const p = new Playback(T);
    p.toggle();
    p.step(1);
    expect([p.playing, p.tau]).toEqual([false, 0.125]);
    p.step(-5);
    expect(p.tau).toBe(0);
    p.end();
    expect(p.tau).toBe(0.5);
    p.home();
    expect(p.tau).toBe(0);
    p.seekFrame(3);
    expect([p.frame(), p.tau]).toEqual([3, 0.375]);
    expect(() => p.seekFrame(5)).toThrow(/frame 5/);
  });

  it("keeps the speed within its list", () => {
    const p = new Playback(T);
    for (let i = 0; i < 20; i += 1) p.slower();
    expect(p.speed).toBe(SPEEDS[0]);
    for (let i = 0; i < 20; i += 1) p.faster();
    expect(p.speed).toBe(SPEEDS[SPEEDS.length - 1]);
  });
});

describe("keys and marks", () => {
  it("maps the replay keys", () => {
    expect(keyAction(" ")).toBe("toggle");
    expect(keyAction("ArrowLeft")).toBe("back");
    expect(keyAction("ArrowRight")).toBe("forward");
    expect(keyAction("Home")).toBe("home");
    expect(keyAction("End")).toBe("end");
    expect(keyAction("[")).toBe("slower");
    expect(keyAction("]")).toBe("faster");
    expect(keyAction("w")).toBeNull();
  });

  it("lists the blocked frames", () => {
    expect(blockedFrames([false, true, false, true, true])).toEqual([1, 3, 4]);
  });
});
