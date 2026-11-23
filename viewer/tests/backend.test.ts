// The render backend (ruling 4): the viewer reaches the splat library only through RenderBackend. The Spark adapter
// is tested here with stand-in pieces and a stand-in renderer (Node has no WebGL); the bake-off and the browser
// smoke test cover real drawing.
import { type Group, Matrix4, type Object3D, PerspectiveCamera, Quaternion, Scene, Vector3 } from "three";
import { describe, expect, it } from "vitest";
import type { OpenCvCamera } from "../src/bundle/types";
import { applyOpenCvCamera, makeWorldRoot, poseMatrix } from "../src/math/conventions";
import type { RenderBackend } from "../src/render/backend";
import { guardProjection, SparkBackend } from "../src/render/spark";
import { type Deferred, fakePieces } from "./fake-pieces";

const CAM: OpenCvCamera = {
  name: "c",
  R: [
    [1, 0, 0],
    [0, 0, -1],
    [0, 1, 0],
  ],
  t: [0, 1.2, 4],
  fx: 900,
  fy: 910,
  cx: 655.5,
  cy: 351.25,
  w: 1280,
  h: 720,
};

function setup(counts: Record<string, number> = { "bg.ply": 100, "obj_7.ply": 12 }) {
  const scene = new Scene();
  const root: Group = makeWorldRoot();
  scene.add(root);
  const camera = new PerspectiveCamera();
  root.add(camera);
  const calls: { scene: Scene; camera: PerspectiveCamera }[] = [];
  const renderer = { render: (s: Scene, c: PerspectiveCamera) => void calls.push({ scene: s, camera: c }) };
  const { factory, pending } = fakePieces(counts);
  const backend: RenderBackend = new SparkBackend({ renderer, scene, root, pieces: factory });
  return { scene, root, camera, renderer, calls, pending, backend };
}

/** The piece object still loading under id -1 (pieceObject reads the same map). */
function root0(b: RenderBackend): Object3D {
  return (b as SparkBackend).pieceObject(-1);
}

async function loaded(b: RenderBackend, pending: Map<string, Deferred>, url: string, id: number): Promise<void> {
  const p = b.loadPiece(url, id);
  pending.get(url)?.resolve();
  await p;
}

describe("SparkBackend (RenderBackend)", () => {
  it("adds each piece under the world root, counts its Gaussians once loaded", async () => {
    const { root, pending, backend } = setup();
    expect(backend.gaussianCount()).toBe(0);
    const p = backend.loadPiece("bg.ply", -1);
    expect(root.children).toHaveLength(2); // the camera and the piece, from the start of the load
    expect(backend.gaussianCount()).toBe(0);
    pending.get("bg.ply")?.resolve();
    await p;
    expect(backend.gaussianCount()).toBe(100);
    await loaded(backend, pending, "obj_7.ply", 7);
    expect(backend.gaussianCount()).toBe(112);
  });

  it("refuses a second piece with the same id", async () => {
    const { pending, backend } = setup();
    await loaded(backend, pending, "obj_7.ply", 7);
    await expect(backend.loadPiece("obj_7.ply", 7)).rejects.toThrow(/piece 7/);
  });

  it("drops a piece whose load fails and passes the error on", async () => {
    const { root, pending, backend } = setup();
    const p = backend.loadPiece("bg.ply", -1);
    pending.get("bg.ply")?.reject(new Error("bad ply"));
    await expect(p).rejects.toThrow(/bad ply/);
    expect(root.children).toHaveLength(1); // only the camera
    expect(backend.gaussianCount()).toBe(0);
    await loaded(backend, pending, "bg.ply", -1); // the id is free again
    expect(backend.gaussianCount()).toBe(100);
  });

  it("frees a piece whose load fails (B-M5)", async () => {
    const { pending, backend } = setup();
    const p = backend.loadPiece("bg.ply", -1);
    let disposed = 0;
    const object = root0(backend);
    (object as Object3D & { dispose?: () => void }).dispose = () => {
      disposed += 1;
    };
    pending.get("bg.ply")?.reject(new Error("bad ply"));
    await expect(p).rejects.toThrow(/bad ply/);
    expect(disposed).toBe(1);
  });

  it("loads a piece hidden and uncounted until it is shown (a staged swap)", async () => {
    const { pending, backend } = setup();
    await loaded(backend, pending, "bg.ply", -1);
    const p = backend.loadPiece("obj_7.ply", 7, { hidden: true });
    pending.get("obj_7.ply")?.resolve();
    await p;
    const object = (backend as SparkBackend).pieceObject(7);
    expect(object.visible).toBe(false);
    expect(backend.gaussianCount()).toBe(100);
    backend.setPieceVisible(7, true);
    expect(object.visible).toBe(true);
    expect(backend.gaussianCount()).toBe(112);
  });

  it("places a piece by its matrix inside the z-up root, as recorded", async () => {
    const { scene, pending, backend } = setup();
    await loaded(backend, pending, "obj_7.ply", 7);
    const pose = poseMatrix({ pos: [1, 2, 0.5], xyzw: [0, 0, Math.sin(0.3), Math.cos(0.3)] });
    backend.setPieceMatrix(7, pose);
    scene.updateMatrixWorld(true);
    // the piece's local origin, in the z-up world, is the pose translation; in three.js (y-up) it is (x, z, −y)
    const piece = (backend as SparkBackend).pieceObject(7);
    const origin = new Vector3().setFromMatrixPosition(piece.matrixWorld);
    expect(origin.x).toBeCloseTo(1, 12);
    expect(origin.y).toBeCloseTo(0.5, 12);
    expect(origin.z).toBeCloseTo(-2, 12);
    // and the matrix is taken whole (no decompose round trip), and kept even if the caller reuses its matrix
    expect(piece.matrix.equals(pose)).toBe(true);
    expect(piece.matrixAutoUpdate).toBe(false);
    pose.identity();
    expect(piece.matrix.equals(new Matrix4())).toBe(false);
  });

  it("moves a piece every frame: each new matrix replaces the last", async () => {
    const { scene, pending, backend } = setup();
    await loaded(backend, pending, "obj_7.ply", 7);
    const piece = (backend as SparkBackend).pieceObject(7);
    for (let i = 0; i < 5; i += 1) {
      const m = new Matrix4().compose(
        new Vector3(0.1 * i, 0, 0),
        new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), 0.2 * i),
        new Vector3(1, 1, 1),
      );
      backend.setPieceMatrix(7, m);
      scene.updateMatrixWorld(true);
      expect(new Vector3().setFromMatrixPosition(piece.matrixWorld).x).toBeCloseTo(0.1 * i, 12);
    }
  });

  it("removes a piece (the world toggle): out of the root and the count, and its id is free again", async () => {
    const { root, pending, backend } = setup();
    await loaded(backend, pending, "bg.ply", -1);
    await loaded(backend, pending, "obj_7.ply", 7);
    const object = (backend as SparkBackend).pieceObject(7);
    let disposed = 0;
    (object as Object3D & { dispose?: () => void }).dispose = () => {
      disposed += 1;
    };
    backend.removePiece(7);
    expect(root.children).toHaveLength(2); // the camera and the background
    expect(object.parent).toBeNull();
    expect(disposed).toBe(1);
    expect(backend.gaussianCount()).toBe(100);
    expect(() => backend.setPieceMatrix(7, new Matrix4())).toThrow(/piece 7/);
    expect(() => backend.removePiece(7)).toThrow(/piece 7/);
    await loaded(backend, pending, "obj_7.ply", 7);
    expect(backend.gaussianCount()).toBe(112);
  });

  it("refuses a matrix for a piece it does not have", () => {
    const { backend } = setup();
    expect(() => backend.setPieceMatrix(3, new Matrix4())).toThrow(/piece 3/);
  });

  it("renders the whole scene with the viewer's camera", async () => {
    const { scene, camera, calls, pending, backend } = setup();
    await loaded(backend, pending, "bg.ply", -1);
    applyOpenCvCamera(camera, CAM);
    backend.render(camera);
    expect(calls).toHaveLength(1);
    expect(calls[0]?.scene).toBe(scene);
    expect(calls[0]?.camera).toBe(camera);
  });

  it("keeps the intrinsics projection: rendering guards camera.updateProjectionMatrix()", async () => {
    const { camera, pending, backend } = setup();
    await loaded(backend, pending, "bg.ply", -1);
    applyOpenCvCamera(camera, CAM);
    const want = camera.projectionMatrix.clone();
    const wantInverse = camera.projectionMatrixInverse.clone();
    backend.render(camera);
    camera.fov = 10; // a three.js helper or a resize handler would now rebuild a centred projection
    camera.updateProjectionMatrix();
    expect(camera.projectionMatrix.equals(want)).toBe(true);
    expect(camera.projectionMatrixInverse.equals(wantInverse)).toBe(true);
  });
});

describe("guardProjection", () => {
  it("makes updateProjectionMatrix() keep the projection, on that camera only", () => {
    const guarded = new PerspectiveCamera();
    const other = new PerspectiveCamera();
    applyOpenCvCamera(guarded, CAM);
    applyOpenCvCamera(other, CAM);
    const want = guarded.projectionMatrix.clone();
    guardProjection(guarded);
    guardProjection(guarded); // idempotent
    guarded.updateProjectionMatrix();
    other.updateProjectionMatrix();
    expect(guarded.projectionMatrix.equals(want)).toBe(true);
    expect(other.projectionMatrix.equals(want)).toBe(false); // the off-centre principal point is lost there
  });
});
