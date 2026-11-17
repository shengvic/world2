// Orbit and fly cameras (S5-R3). Every free camera gets its projection in one place (camera/free.ts), from the
// field of view and the view size, on creation, on resize and on zoom; nothing relies on three.js rebuilding it
// after the first frame (the render backend guards updateProjectionMatrix()).
import { type Group, Matrix4, type Scene, Vector3 } from "three";
import { describe, expect, it } from "vitest";
import { FlyControl } from "../src/camera/fly";
import { applyFreeCamera, freeIntrinsics, lookAtOpenCv } from "../src/camera/free";
import { OrbitControl } from "../src/camera/orbit";
import { ndcToPixel, projectionFromIntrinsics } from "../src/math/conventions";
import { SparkBackend } from "../src/render/spark";
import { World } from "../src/scene/world";

function standInWorld(w: number, h: number): { world: World; renders: number[] } {
  const renders: number[] = [];
  const world = new World({
    width: w,
    height: h,
    backend: (scene: Scene, root: Group) =>
      new SparkBackend({ renderer: { render: () => void renders.push(1) }, scene, root }),
  });
  return { world, renders };
}

function project(world: World, p: [number, number, number]): [number, number] {
  world.scene.updateMatrixWorld(true);
  const v = new Vector3(...p).applyMatrix4(world.root.matrixWorld).project(world.camera);
  return ndcToPixel(v, world.width, world.height);
}

describe("free-camera projection", () => {
  it("is built from the field of view and the view size, with the principal point at the centre", () => {
    const k = freeIntrinsics(90, 200, 100); // tan 45° is 0.9999999999999999 in doubles, so compare to 12 digits
    const want = { fx: 50, fy: 50, cx: 100, cy: 50, w: 200, h: 100 };
    expect(Object.keys(k).sort()).toEqual(Object.keys(want).sort());
    for (const [key, v] of Object.entries(want)) expect(k[key as keyof typeof want]).toBeCloseTo(v, 12);
  });

  it("changes the orbit camera's projection on a resize after the first render", () => {
    const { world, renders } = standInWorld(1280, 720);
    expect(world.mode).toBe("orbit");
    world.render();
    expect(renders).toHaveLength(1);
    const before = world.camera.projectionMatrix.clone();
    world.resize(720, 720);
    world.render();
    expect(renders).toHaveLength(2);
    const after = world.camera.projectionMatrix;
    expect(after.equals(before)).toBe(false);
    const want = projectionFromIntrinsics(freeIntrinsics(world.control.fovDeg, 720, 720));
    expect(after.equals(want)).toBe(true);
    // aspect 1: the x and y focal terms are equal now; the inverse follows the projection
    expect(after.elements[0]).toBeCloseTo(after.elements[5] as number, 12);
    const id = new Matrix4().multiplyMatrices(world.camera.projectionMatrixInverse, after);
    for (const [i, v] of id.elements.entries()) expect(v).toBeCloseTo(new Matrix4().elements[i] as number, 9);
  });

  it("changes the fly camera's projection on zoom", () => {
    const { world } = standInWorld(1280, 720);
    world.setMode("fly");
    world.render();
    const before = world.camera.projectionMatrix.clone();
    world.wheel(-200);
    world.render();
    expect(world.camera.projectionMatrix.equals(before)).toBe(false);
    expect(
      world.camera.projectionMatrix.equals(projectionFromIntrinsics(freeIntrinsics(world.control.fovDeg, 1280, 720))),
    ).toBe(true);
  });
});

describe("orbit camera", () => {
  it("looks at its target: the target lands on the image centre, z up stays up", () => {
    const { world } = standInWorld(1280, 720);
    const orbit = world.control as OrbitControl;
    orbit.target = [0.5, -0.4, 0.6];
    world.render();
    const [u, v] = project(world, orbit.target);
    expect(u).toBeCloseTo(640, 6);
    expect(v).toBeCloseTo(360, 6);
    // a point above the target is drawn above it
    expect(project(world, [0.5, -0.4, 1.6])[1]).toBeLessThan(v);
  });

  it("turns about the target on drag and keeps its distance; dollies on the wheel", () => {
    const orbit = new OrbitControl([0, 0, 0.5], 4);
    const r0 = new Vector3(...orbit.eye()).distanceTo(new Vector3(0, 0, 0.5));
    orbit.drag(120, 40);
    const r1 = new Vector3(...orbit.eye()).distanceTo(new Vector3(0, 0, 0.5));
    expect(r1).toBeCloseTo(r0, 9);
    orbit.drag(0, 1e6); // elevation is clamped short of the pole, so the view stays defined
    expect(Number.isFinite(lookAtOpenCv(orbit.eye(), orbit.target, 50, 10, 10).R[0]?.[0])).toBe(true);
    orbit.wheel(100);
    expect(orbit.radius).toBeGreaterThan(4);
  });

  it("frames a floor polygon from above its centre", () => {
    const orbit = OrbitControl.framing([
      [-3, -2.5],
      [3, -2.5],
      [3, 2.5],
      [-3, 2.5],
    ]);
    expect(orbit.target[0]).toBeCloseTo(0, 12);
    expect(orbit.target[1]).toBeCloseTo(0, 12);
    expect(orbit.eye()[2]).toBeGreaterThan(1);
  });
});

describe("fly camera", () => {
  it("starts where the orbit camera was, looking the same way", () => {
    const orbit = new OrbitControl([1, 2, 0.5], 3);
    const fly = FlyControl.from(orbit.eye(), orbit.target, orbit.fovDeg);
    const a = lookAtOpenCv(orbit.eye(), orbit.target, orbit.fovDeg, 100, 100);
    const b = fly.toOpenCv(100, 100);
    for (const [i, row] of a.R.entries()) for (const [j, v] of row.entries()) expect(b.R[i]?.[j]).toBeCloseTo(v, 9);
    for (const [i, v] of a.t.entries()) expect(b.t[i]).toBeCloseTo(v, 9);
  });

  it("moves forward along its view, and strafes right in the image", () => {
    const fly = FlyControl.from([0, 0, 1], [0, 5, 1], 60);
    fly.move({ forward: 1, right: 0, up: 0 }, 1);
    expect(fly.position[1]).toBeGreaterThan(0);
    expect(fly.position[0]).toBeCloseTo(0, 12);
    fly.move({ forward: 0, right: 1, up: 0 }, 1);
    expect(fly.position[0]).toBeGreaterThan(0); // looking along +y in a z-up world, right is +x
    fly.move({ forward: 0, right: 0, up: 1 }, 1);
    expect(fly.position[2]).toBeGreaterThan(1);
  });

  it("applies through applyFreeCamera like any OpenCV camera", () => {
    const { world } = standInWorld(640, 480);
    const fly = FlyControl.from([0, -3, 1.2], [0, 0, 1.2], 55);
    applyFreeCamera(world.camera, fly, 640, 480);
    expect(world.camera.projectionMatrix.equals(projectionFromIntrinsics(freeIntrinsics(55, 640, 480)))).toBe(true);
  });
});

describe("FlyControl.from with the eye on the target (B-M7)", () => {
  it("keeps a finite pitch and yaw", () => {
    const fly = FlyControl.from([1, 2, 3], [1, 2, 3], 50);
    expect(Number.isFinite(fly.pitch)).toBe(true);
    expect(Number.isFinite(fly.yaw)).toBe(true);
    expect(fly.forward().every(Number.isFinite)).toBe(true);
  });
});
