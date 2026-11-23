// S5-A5: track sampling (ruling 21). At a frame time the recorded pose comes back bit for bit; between frames the
// position is a lerp and the rotation a shortest-path slerp of unit length; past the end it clamps to the last frame.
// The track is built through the loader's poseFrom7, the one place w x y z becomes x y z w.
import { describe, expect, it } from "vitest";
import { poseFrom7 } from "../src/bundle/load";
import type { Pose, QuatXyzw } from "../src/bundle/types";
import { frameIndex, type SampledTrack, sampleTrack, slerpXyzw } from "../src/replay/track";

function unitWxyz(w: number, x: number, y: number, z: number): [number, number, number, number] {
  const n = Math.hypot(w, x, y, z);
  return [w / n, x / n, y / n, z / n];
}

// non-uniform times; frame 2 → 3 flips the quaternion's sign (the same rotation family, opposite hemisphere)
const T = [0, 0.125, 0.3, 0.375, 0.5, 0.625];
const Q = [
  unitWxyz(1, 0, 0, 0),
  unitWxyz(0.9, 0.1, -0.2, 0.3),
  unitWxyz(0.7, 0.2, 0.1, 0.6),
  unitWxyz(-0.68, -0.22, -0.12, -0.62),
  unitWxyz(0.3, -0.5, 0.4, 0.7),
  unitWxyz(0.31, 0.12, -0.91, 0.05),
];

function makeTrack(): SampledTrack {
  const pose = (k: number, s: number): Pose =>
    poseFrom7([0.1 * k + s, -0.37 * k * s, 0.05 + 0.013 * k, ...(Q[(k + s) % Q.length] as number[])]);
  return {
    t: T,
    objPose: T.map((_, k) => [pose(k, 0), pose(k, 1), pose(k, 2)]),
    robotBase: T.map((_, k) => pose(k, 6)), // (k + 6) % 6 = k: the robot's frames 2 → 3 carry the sign flip
  };
}

function expectBitIdentical(got: Pose, want: Pose): void {
  const a = [...got.pos, ...got.xyzw];
  const b = [...want.pos, ...want.xyzw];
  expect(a.length).toBe(b.length);
  a.forEach((v, i) => {
    expect(Object.is(v, b[i])).toBe(true);
  });
}

function norm(q: QuatXyzw): number {
  return Math.hypot(q[0], q[1], q[2], q[3]);
}

function dot(a: QuatXyzw, b: QuatXyzw): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

describe("track sampling", () => {
  it("returns the recorded poses bit for bit at every t[k]", () => {
    const tr = makeTrack();
    tr.t.forEach((tk, k) => {
      const s = sampleTrack(tr, tk);
      expect(s.k).toBe(k);
      expect(s.a).toBe(0);
      (tr.objPose[k] as Pose[]).forEach((p, j) => {
        expectBitIdentical(s.objects[j] as Pose, p);
      });
      expectBitIdentical(s.robot, tr.robotBase[k] as Pose);
    });
  });

  it("takes k as the largest index with t[k] <= tau", () => {
    expect(frameIndex(T, 0.2)).toBe(1);
    expect(frameIndex(T, 0.3)).toBe(2);
    expect(frameIndex(T, 0.2999)).toBe(1);
    expect(frameIndex(T, -1)).toBe(0);
    expect(frameIndex(T, 99)).toBe(T.length - 1);
  });

  it("keeps |q| = 1 within 1e-6 between frames and lerps the position", () => {
    const tr = makeTrack();
    for (let k = 0; k + 1 < T.length; k += 1) {
      for (const a of [0.01, 0.25, 0.5, 0.77, 0.99]) {
        const tau = (T[k] as number) + a * ((T[k + 1] as number) - (T[k] as number));
        const s = sampleTrack(tr, tau);
        expect(s.k).toBe(k);
        expect(s.a).toBeCloseTo(a, 12);
        for (const p of [...s.objects, s.robot]) expect(Math.abs(norm(p.xyzw) - 1)).toBeLessThanOrEqual(1e-6);
        const p0 = tr.robotBase[k] as Pose;
        const p1 = tr.robotBase[k + 1] as Pose;
        s.robot.pos.forEach((v, i) => {
          expect(v).toBeCloseTo((p0.pos[i] as number) + s.a * ((p1.pos[i] as number) - (p0.pos[i] as number)), 12);
        });
      }
    }
  });

  it("takes the short way round when the next quaternion has the opposite sign", () => {
    const tr = makeTrack();
    const q2 = (tr.robotBase[2] as Pose).xyzw;
    const q3 = (tr.robotBase[3] as Pose).xyzw;
    expect(dot(q2, q3)).toBeLessThan(0); // the fixture really flips
    const mid = sampleTrack(tr, ((T[2] as number) + (T[3] as number)) / 2).robot.xyzw;
    // q3 is close to −q2: the short path stays next to q2 (a long path would swing through ~180°)
    expect(Math.abs(dot(mid, q2))).toBeGreaterThan(0.99);
    expect(Math.abs(norm(mid) - 1)).toBeLessThanOrEqual(1e-6);
    // and the exact antipode is the same rotation all the way
    const back: QuatXyzw = [-q2[0], -q2[1], -q2[2], -q2[3]];
    for (const a of [0.1, 0.5, 0.9]) expect(Math.abs(dot(slerpXyzw(q2, back, a), q2))).toBeCloseTo(1, 12);
  });

  it("clamps times past the end to the last frame (and before the start to the first)", () => {
    const tr = makeTrack();
    const last = T.length - 1;
    for (const tau of [T[last] as number, (T[last] as number) + 1e-9, 5, Number.POSITIVE_INFINITY]) {
      const s = sampleTrack(tr, tau);
      expect(s.k).toBe(last);
      expect(s.a).toBe(0);
      expectBitIdentical(s.robot, tr.robotBase[last] as Pose);
      (tr.objPose[last] as Pose[]).forEach((p, j) => {
        expectBitIdentical(s.objects[j] as Pose, p);
      });
    }
    const s0 = sampleTrack(tr, -3);
    expect(s0.k).toBe(0);
    expectBitIdentical(s0.robot, tr.robotBase[0] as Pose);
  });
});
