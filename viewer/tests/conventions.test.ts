// S5-A4: the golden conventions fixture, written by `world2 viewer conventions`, through the three.js pipeline.
// Every camera × world point lands within 0.5 px of `Camera.project`; a transposed `R` cannot.
import { type Group, PerspectiveCamera, Scene, Vector3 } from "three";
import { describe, expect, it } from "vitest";
import fixture from "../../tests/fixtures/viewer_conventions.json";
import { poseFromWxyz } from "../src/bundle/load";
import type { OpenCvCamera, Vec3 } from "../src/bundle/types";
import {
  applyOpenCvCamera,
  boxCornersLocal,
  fitCameraToView,
  makeWorldRoot,
  ndcToPixel,
  poseMatrix,
  viewToRecorded,
} from "../src/math/conventions";

const TOL_PX = 0.5; // S5-A4, kept exactly
const TOL_M = 1e-9;

interface Projected {
  uv: [number, number];
  depth: number;
}

/** World point (z-up, OpenCV camera) → pixel and depth, through a scene graph as the viewer builds it. */
function projectAll(cam: OpenCvCamera, points: readonly Vec3[]): Projected[] {
  const scene = new Scene();
  const root: Group = makeWorldRoot();
  scene.add(root);
  const camera = new PerspectiveCamera();
  root.add(camera);
  applyOpenCvCamera(camera, cam);
  scene.updateMatrixWorld(true);
  return points.map((p) => {
    const v = new Vector3(p[0], p[1], p[2]).applyMatrix4(root.matrixWorld);
    const depth = -v.clone().applyMatrix4(camera.matrixWorldInverse).z;
    return { uv: ndcToPixel(v.clone().project(camera), cam.w, cam.h), depth };
  });
}

function maxErrorPx(cameras: readonly OpenCvCamera[]): number {
  let worst = 0;
  for (const cam of cameras) {
    const want = fixture.pixels[cam.name as keyof typeof fixture.pixels];
    const got = projectAll(cam, fixture.points_world as Vec3[]);
    got.forEach((g, i) => {
      const w = want.uv[i] as number[];
      const err = Math.hypot(g.uv[0] - (w[0] as number), g.uv[1] - (w[1] as number));
      worst = Math.max(worst, Number.isFinite(err) ? err : Number.POSITIVE_INFINITY);
    });
  }
  return worst;
}

const cameras = fixture.cameras as unknown as OpenCvCamera[];

describe("conventions fixture through three.js", () => {
  it("is the fixture this test was written for", () => {
    expect(fixture.schema).toBe("world2.viewer-conventions/1");
    expect(fixture.frame.quaternion).toBe("wxyz");
    expect(cameras).toHaveLength(2);
    expect(fixture.points_world.length).toBeGreaterThan(0);
  });

  it("projects every camera × world point within 0.5 px, at the fixture's depth", () => {
    for (const cam of cameras) {
      const want = fixture.pixels[cam.name as keyof typeof fixture.pixels];
      const got = projectAll(cam, fixture.points_world as Vec3[]);
      expect(got).toHaveLength(want.uv.length);
      got.forEach((g, i) => {
        const w = want.uv[i] as number[];
        const err = Math.hypot(g.uv[0] - (w[0] as number), g.uv[1] - (w[1] as number));
        expect(err, `${cam.name} point ${i}`).toBeLessThan(TOL_PX);
        expect(Math.abs(g.depth - (want.depth[i] as number)), `${cam.name} depth ${i}`).toBeLessThan(1e-6);
      });
    }
    expect(maxErrorPx(cameras)).toBeLessThan(TOL_PX);
  });

  it("fails with a transposed R", () => {
    const transposed = cameras.map((c) => ({
      ...c,
      R: [0, 1, 2].map((i) => [0, 1, 2].map((j) => (c.R[j] as number[])[i] as number)),
    })) as OpenCvCamera[];
    expect(maxErrorPx(transposed)).toBeGreaterThan(TOL_PX);
  });

  it("places box corners and local points with the loader's quaternion", () => {
    for (const o of fixture.objects) {
      const m = poseMatrix(poseFromWxyz(o.pos, o.quat));
      const corners = boxCornersLocal(o.size as Vec3).map((c) => new Vector3(...c).applyMatrix4(m));
      corners.forEach((c, k) => {
        const w = o.corners_world[k] as number[];
        expect(c.distanceTo(new Vector3(w[0], w[1], w[2])), `${o.name} corner ${k}`).toBeLessThan(TOL_M);
      });
    }
    for (const entry of fixture.points_local) {
      const o = fixture.objects.find((x) => x.id === entry.object_id);
      if (o === undefined) throw new Error(`no object ${entry.object_id}`);
      const m = poseMatrix(poseFromWxyz(o.pos, o.quat));
      entry.local.forEach((p, k) => {
        const got = new Vector3(p[0], p[1], p[2]).applyMatrix4(m);
        const w = entry.world[k] as number[];
        expect(got.distanceTo(new Vector3(w[0], w[1], w[2])), `${o.name} point ${k}`).toBeLessThan(TOL_M);
      });
    }
  });
});

describe("robot camera fitted into the canvas", () => {
  it("draws every fixture point where Camera.project puts it, after mapping canvas pixels back", () => {
    for (const cam of fixture.cameras as OpenCvCamera[]) {
      for (const [W, H] of [
        [704, 551],
        [301, 700],
        [cam.w, cam.h],
      ] as const) {
        const fit = fitCameraToView(cam, W, H);
        expect(fit.camera.w).toBe(W);
        expect(fit.camera.h).toBe(H);
        // undistorted: one scale for both axes, the recorded image centred in the canvas
        expect(fit.camera.fx / cam.fx).toBeCloseTo(fit.camera.fy / cam.fy, 12);
        const want = fixture.pixels[cam.name as keyof typeof fixture.pixels];
        projectAll(fit.camera, fixture.points_world as Vec3[]).forEach((g, i) => {
          const [u, v] = viewToRecorded(g.uv, fit);
          const w = want.uv[i] as number[];
          expect(Math.hypot(u - (w[0] as number), v - (w[1] as number))).toBeLessThan(1e-6);
        });
      }
    }
  });
});
