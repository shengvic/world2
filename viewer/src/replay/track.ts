// Replay sampling (ruling 21, S5-A5), pure maths with no three.js. For a time τ, k is the largest index with
// t[k] ≤ τ and a = (τ − t[k]) / (t[k+1] − t[k]). Position: lerp. Rotation: shortest-path slerp, normalised.
// At a = 0 the stored pose is returned unchanged (the same object, so bit for bit); before the start the first
// frame and past the end the last frame. The wxyz → xyzw reorder happened once, in the loader.
import type { Pose, QuatXyzw, Track, Vec3 } from "../bundle/types";

/** What sampling needs of a track. */
export type SampledTrack = Pick<Track, "t" | "objPose" | "robotBase">;

export interface TrackSample {
  /** The frame at or before τ. */
  k: number;
  /** How far τ is from t[k] to t[k+1], in [0, 1); 0 at a frame time and when clamped. */
  a: number;
  /** One pose per tracked object, in the track's object order. */
  objects: Pose[];
  robot: Pose;
}

/** The largest k with t[k] ≤ τ, clamped to [0, T − 1] (times are increasing). */
export function frameIndex(t: readonly number[], tau: number): number {
  if (t.length === 0) throw new Error("a track has at least one frame");
  if (!(tau >= (t[0] as number))) return 0;
  let lo = 0;
  let hi = t.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if ((t[mid] as number) <= tau) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** Shortest-path spherical interpolation of unit quaternions (x y z w), normalised. */
export function slerpXyzw(q0: QuatXyzw, q1: QuatXyzw, a: number): QuatXyzw {
  let [x1, y1, z1, w1] = q1;
  let d = q0[0] * x1 + q0[1] * y1 + q0[2] * z1 + q0[3] * w1;
  if (d < 0) {
    // q and −q are the same rotation: take the one on q0's side
    [x1, y1, z1, w1] = [-x1, -y1, -z1, -w1];
    d = -d;
  }
  let s0: number;
  let s1: number;
  if (d > 0.9995) {
    // nearly parallel: a normalised lerp is exact to well below 1e-6 here
    s0 = 1 - a;
    s1 = a;
  } else {
    const theta = Math.acos(Math.min(1, d));
    const sin = Math.sin(theta);
    s0 = Math.sin((1 - a) * theta) / sin;
    s1 = Math.sin(a * theta) / sin;
  }
  const q: QuatXyzw = [s0 * q0[0] + s1 * x1, s0 * q0[1] + s1 * y1, s0 * q0[2] + s1 * z1, s0 * q0[3] + s1 * w1];
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

/** p0 at a = 0 (unchanged), else position lerp and rotation slerp toward p1. */
export function samplePose(p0: Pose, p1: Pose, a: number): Pose {
  if (a === 0) return p0;
  const pos = p0.pos.map((v, i) => v + a * ((p1.pos[i] as number) - v)) as Vec3;
  return { pos, xyzw: slerpXyzw(p0.xyzw, p1.xyzw, a) };
}

/** Every pose of the track at time τ (ruling 21). */
export function sampleTrack(track: SampledTrack, tau: number): TrackSample {
  const k = frameIndex(track.t, tau);
  const last = track.t.length - 1;
  const t0 = track.t[k] as number;
  const a = k >= last || !(tau > t0) ? 0 : Math.min(1, (tau - t0) / ((track.t[k + 1] as number) - t0));
  const objs0 = track.objPose[k] as Pose[];
  const robot0 = track.robotBase[k] as Pose;
  if (a === 0) return { k, a, objects: objs0, robot: robot0 };
  const objs1 = track.objPose[k + 1] as Pose[];
  return {
    k,
    a,
    objects: objs0.map((p, j) => samplePose(p, objs1[j] as Pose, a)),
    robot: samplePose(robot0, track.robotBase[k + 1] as Pose, a),
  };
}
