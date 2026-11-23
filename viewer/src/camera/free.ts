// Free cameras (S5-R3): the orbit and fly controls. Each control is a pose plus a vertical field of view; it turns
// into an OpenCV camera (R, t, fx fy cx cy w h) and goes through the same convention bridge as a recorded camera.
// This file is the one place a free camera's projection is written, from the field of view and the view size, on
// creation, on resize, on zoom and every frame; nothing relies on three.js rebuilding it (the render backend
// guards updateProjectionMatrix()).
import type { PerspectiveCamera } from "three";
import type { OpenCvCamera, Vec3 } from "../bundle/types";
import { applyOpenCvCamera } from "../math/conventions";

export type Intrinsics = Pick<OpenCvCamera, "fx" | "fy" | "cx" | "cy" | "w" | "h">;

/** A control that can be drawn: a vertical field of view and an OpenCV camera for a view size. */
export interface FreeControl {
  fovDeg: number;
  toOpenCv(w: number, h: number): OpenCvCamera;
}

/** Square pixels, principal point at the image centre, vertical field of view `fovYDeg`. */
export function freeIntrinsics(fovYDeg: number, w: number, h: number): Intrinsics {
  const fy = h / 2 / Math.tan((fovYDeg * Math.PI) / 360);
  return { fx: fy, fy, cx: w / 2, cy: h / 2, w, h };
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function normalize(a: Vec3): Vec3 {
  const n = Math.hypot(a[0], a[1], a[2]);
  if (!(n > 0)) throw new Error("a camera direction must not be zero");
  return [a[0] / n, a[1] / n, a[2] / n];
}

/** World → camera for an eye looking at a target in the z-up world (OpenCV axes: x right, y down, z forward). */
export function lookAtOpenCv(eye: Vec3, target: Vec3, fovDeg: number, w: number, h: number): OpenCvCamera {
  const z = normalize(sub(target, eye));
  const x = normalize(cross(z, [0, 0, 1]));
  const y = cross(z, x);
  const R = [x, y, z];
  const t = R.map((row) => -(row[0] * eye[0] + row[1] * eye[1] + row[2] * eye[2]));
  return { name: "free", R, t, ...freeIntrinsics(fovDeg, w, h) };
}

/** Pose `camera` (a child of the world root) from a free control, projection included, for a w × h view. */
export function applyFreeCamera(camera: PerspectiveCamera, control: FreeControl, w: number, h: number): void {
  applyOpenCvCamera(camera, control.toOpenCv(w, h));
}
