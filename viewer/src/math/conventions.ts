// The convention maths (spec §5.3). The bundle keeps the repo's conventions: a z-up world, OpenCV cameras
// (x right, y down, z forward; R world→camera, t) and fx fy cx cy w h intrinsics. three.js is y-up with cameras
// looking down −z. The bridge:
//   - one root node, rotated −90° about x, holds the whole world, so every pose is applied as recorded;
//   - a camera's local matrix (inside the root) is [Rᵀ | −Rᵀt] with its y and z axes flipped;
//   - the projection matrix is built from all six intrinsics, so an off-centre principal point survives.
// Pixels are continuous, from the image's top-left corner; the centre of pixel (0, 0) is (0.5, 0.5).
// Quaternions arrive here already in x y z w (the loader reorders them, nowhere else).
import { Group, Matrix4, type PerspectiveCamera, Quaternion, Vector3 } from "three";
import type { OpenCvCamera, Pose, Vec3 } from "../bundle/types";

export const DEFAULT_NEAR = 0.01;
export const DEFAULT_FAR = 1000;

/** z-up → y-up: −90° about x, so (x, y, z) ↦ (x, z, −y). */
export function zUpToYUp(): Matrix4 {
  return new Matrix4().makeRotationX(-Math.PI / 2);
}

/** The root node that holds the whole (z-up) world inside a y-up three.js scene. */
export function makeWorldRoot(): Group {
  const root = new Group();
  root.name = "world2-world-z-up";
  root.quaternion.setFromRotationMatrix(zUpToYUp());
  return root;
}

/** Camera → world in the z-up world, for a three.js camera (OpenCV axes with y and z flipped). */
export function cameraToWorld(cam: Pick<OpenCvCamera, "R" | "t">): Matrix4 {
  const r = (i: number, j: number): number => {
    const v = cam.R[i]?.[j];
    if (v === undefined) throw new Error("camera R must be 3 × 3");
    return v;
  };
  const t = (i: number): number => {
    const v = cam.t[i];
    if (v === undefined) throw new Error("camera t must have 3 numbers");
    return v;
  };
  // C = −Rᵀ t, the camera centre in the world
  const c = [0, 1, 2].map((j) => -(r(0, j) * t(0) + r(1, j) * t(1) + r(2, j) * t(2))) as Vec3;
  // columns of Rᵀ are the camera axes in the world; three.js uses x, −y, −z of OpenCV
  // biome-ignore format: a 4 × 4 matrix reads best as a grid
  return new Matrix4().set(
    r(0, 0), -r(1, 0), -r(2, 0), c[0],
    r(0, 1), -r(1, 1), -r(2, 1), c[1],
    r(0, 2), -r(1, 2), -r(2, 2), c[2],
    0, 0, 0, 1,
  );
}

/** An OpenGL projection matrix from fx fy cx cy w h (pixels), mapping to the NDC that ndcToPixel inverts. */
export function projectionFromIntrinsics(
  cam: Pick<OpenCvCamera, "fx" | "fy" | "cx" | "cy" | "w" | "h">,
  near = DEFAULT_NEAR,
  far = DEFAULT_FAR,
): Matrix4 {
  const { fx, fy, cx, cy, w, h } = cam;
  // biome-ignore format: a 4 × 4 matrix reads best as a grid
  return new Matrix4().set(
    (2 * fx) / w, 0, 1 - (2 * cx) / w, 0,
    0, (2 * fy) / h, (2 * cy) / h - 1, 0,
    0, 0, -(far + near) / (far - near), (-2 * far * near) / (far - near),
    0, 0, -1, 0,
  );
}

/**
 * Pose a three.js camera, which must be a child of the world root, as an OpenCV camera, with its projection
 * built from the intrinsics. Do not call camera.updateProjectionMatrix() afterwards: it would replace it.
 */
export function applyOpenCvCamera(
  camera: PerspectiveCamera,
  cam: OpenCvCamera,
  near = DEFAULT_NEAR,
  far = DEFAULT_FAR,
): void {
  cameraToWorld(cam).decompose(camera.position, camera.quaternion, camera.scale);
  camera.near = near;
  camera.far = far;
  camera.aspect = cam.w / cam.h;
  camera.projectionMatrix.copy(projectionFromIntrinsics(cam, near, far));
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  camera.updateMatrix();
}

/** A pose (z-up world, x y z w quaternion) as a matrix, applied inside the world root as recorded. */
export function poseMatrix(pose: Pose): Matrix4 {
  const [x, y, z, w] = pose.xyzw;
  return new Matrix4().compose(new Vector3(...pose.pos), new Quaternion(x, y, z, w).normalize(), new Vector3(1, 1, 1));
}

/** NDC (x right, y up, in [−1, 1] across the image) → continuous pixel coordinates from the top-left corner. */
export function ndcToPixel(ndc: { x: number; y: number }, w: number, h: number): [number, number] {
  return [((ndc.x + 1) / 2) * w, ((1 - ndc.y) / 2) * h];
}

/** A box's corners in its local frame, in `box_corners` order (src/world2/proxy/program.py): z = −1 face first,
 * then z = +1; within a face (−,−), (+,−), (+,+), (−,+). */
export function boxCornersLocal(size: Vec3): Vec3[] {
  const [hx, hy, hz] = [size[0] / 2, size[1] / 2, size[2] / 2];
  const face: [number, number][] = [
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, 1],
  ];
  return [-1, 1].flatMap((sz) => face.map(([sx, sy]) => [sx * hx, sy * hy, sz * hz] as Vec3));
}

/** A recorded camera drawn into a W × H canvas: the camera to apply, and the map back to recorded pixels. */
export interface ViewFit {
  /** The recorded camera with its intrinsics scaled by s and shifted by (ox, oy); w × h is the canvas. */
  camera: OpenCvCamera;
  s: number;
  ox: number;
  oy: number;
}

/**
 * Fit a recorded camera's w × h image into a W × H canvas without distortion (one scale, centred; the bands outside
 * show more of the world). A canvas pixel p is recorded pixel (p − o) / s.
 */
export function fitCameraToView(cam: OpenCvCamera, W: number, H: number): ViewFit {
  const s = Math.min(W / cam.w, H / cam.h);
  const ox = (W - s * cam.w) / 2;
  const oy = (H - s * cam.h) / 2;
  const camera = { ...cam, fx: cam.fx * s, fy: cam.fy * s, cx: cam.cx * s + ox, cy: cam.cy * s + oy, w: W, h: H };
  return { camera, s, ox, oy };
}

/** A canvas pixel of a fitted camera → the recorded camera's pixel (continuous, ruling 15). */
export function viewToRecorded(px: readonly [number, number], fit: Pick<ViewFit, "s" | "ox" | "oy">): [number, number] {
  return [(px[0] - fit.ox) / fit.s, (px[1] - fit.oy) / fit.s];
}
