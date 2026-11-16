// The viewer's world (S5-R3), without the page: the three.js scene, the z-up world root, the splat pieces through
// the render backend, the box and room overlays, the floor grid and the free cameras. main.ts wires it to the DOM.
import { GridHelper, Group, Matrix4, PerspectiveCamera, Ray, Scene, Vector3 } from "three";
import type { LoadedBundle, RawProgramObject, Vec3 } from "../bundle/types";
import { FlyControl } from "../camera/fly";
import { applyFreeCamera, type FreeControl } from "../camera/free";
import { OrbitControl } from "../camera/orbit";
import { makeWorldRoot, ndcToPixel, poseMatrix } from "../math/conventions";
import type { RenderBackend } from "../render/backend";
import { type BoxOverlay, labelAnchor, makeBoxOverlay, makeRoomOutline, rayHitsBox, setBoxSelected } from "./overlays";

export type CameraMode = "orbit" | "fly";

export interface WorldOptions {
  width: number;
  height: number;
  /** Makes the render backend for this world's scene and root (SparkBackend.create on the page). */
  backend: (scene: Scene, root: Group) => RenderBackend;
}

export class World {
  readonly scene = new Scene();
  readonly root: Group = makeWorldRoot();
  readonly camera = new PerspectiveCamera();
  readonly backend: RenderBackend;
  readonly boxes = new Map<number, BoxOverlay>();
  readonly grid: GridHelper;
  /** Box overlays (one pose node per object) inside the world root. */
  readonly boxLayer: Group;
  width: number;
  height: number;
  mode: CameraMode = "orbit";
  orbit: OrbitControl;
  fly: FlyControl | null = null;
  selected: number | null = null;
  private room: Group | null = null;
  private floor: [number, number][] = [];

  constructor(opts: WorldOptions) {
    this.width = opts.width;
    this.height = opts.height;
    this.root.add(this.camera);
    this.scene.add(this.root);
    // the grid lies in three.js's y = 0 plane, which the root maps to the floor (z = 0)
    this.grid = new GridHelper(20, 40, 0x56607a, 0x33394a);
    this.grid.name = "floor grid";
    this.scene.add(this.grid);
    this.boxLayer = new Group();
    this.boxLayer.name = "boxes";
    this.root.add(this.boxLayer);
    this.backend = opts.backend(this.scene, this.root);
    this.orbit = OrbitControl.framing([]);
    this.applyCamera();
  }

  get control(): FreeControl {
    return this.mode === "fly" && this.fly !== null ? this.fly : this.orbit;
  }

  /** Load the bundle's pieces and overlays; frame the floor. */
  async load(loaded: LoadedBundle): Promise<void> {
    // ProgramObject is Omit<RawProgramObject, "pose">, and Omit over an index signature leaves its named fields
    // `unknown`; read id and shape through the raw program types (the loader has checked the file)
    const objects = loaded.program.objects.map((o) => {
      const raw = o as unknown as Pick<RawProgramObject, "id" | "shape">;
      return { id: raw.id, shape: raw.shape, pose: o.pose };
    });
    const poses = new Map(objects.map((o) => [o.id, o.pose]));
    for (const piece of loaded.bundle.pieces) {
      await this.backend.loadPiece(new URL(piece.file, loaded.base).href, piece.id);
      const pose = poses.get(piece.id);
      this.backend.setPieceMatrix(piece.id, piece.id === -1 || pose === undefined ? new Matrix4() : poseMatrix(pose));
    }
    for (const o of objects) {
      const size = o.shape?.size;
      if (size === undefined || size.length !== 3) continue;
      const box = makeBoxOverlay(o.id, o.pose, size);
      this.boxes.set(o.id, box);
      this.boxLayer.add(box.poseNode);
    }
    const room = makeRoomOutline(loaded.program.room);
    this.room = new Group();
    this.room.name = "room";
    this.room.add(room);
    this.root.add(this.room);
    this.floor = loaded.program.room.floor_polygon;
    this.reset();
  }

  /** Back to the orbit camera framing the floor. */
  reset(): void {
    this.orbit = OrbitControl.framing(this.floor);
    this.fly = null;
    this.mode = "orbit";
    this.applyCamera();
  }

  setMode(mode: CameraMode): void {
    if (mode === this.mode) return;
    if (mode === "fly") {
      this.fly = FlyControl.from(this.orbit.eye(), this.orbit.target, this.orbit.fovDeg);
    } else if (this.fly !== null) {
      // orbit about the point the fly camera was looking at, at the same distance
      const f = this.fly.forward();
      const r = this.orbit.radius;
      const p = this.fly.position;
      const target: Vec3 = [p[0] + r * f[0], p[1] + r * f[1], p[2] + r * f[2]];
      this.orbit = new OrbitControl(target, r, (this.fly.yaw * 180) / Math.PI + 180, (-this.fly.pitch * 180) / Math.PI);
      this.orbit.fovDeg = this.fly.fovDeg;
    }
    this.mode = mode;
    this.applyCamera();
  }

  drag(dx: number, dy: number): void {
    if (this.mode === "fly" && this.fly !== null) this.fly.look(dx, dy);
    else this.orbit.drag(dx, dy);
    this.applyCamera();
  }

  /** Orbit: dolly. Fly: zoom (field of view). */
  wheel(dy: number): void {
    if (this.mode === "fly" && this.fly !== null) this.fly.wheel(dy);
    else this.orbit.wheel(dy);
    this.applyCamera();
  }

  resize(width: number, height: number): void {
    this.width = width;
    this.height = height;
    this.applyCamera();
  }

  /** The one place the camera's pose and projection are written (creation, resize, zoom, every frame). */
  applyCamera(): void {
    applyFreeCamera(this.camera, this.control, this.width, this.height);
  }

  render(): void {
    this.applyCamera();
    this.scene.updateMatrixWorld();
    this.backend.render(this.camera);
  }

  setBoxesVisible(v: boolean): void {
    this.boxLayer.visible = v;
  }

  setRoomVisible(v: boolean): void {
    if (this.room !== null) this.room.visible = v;
  }

  setGridVisible(v: boolean): void {
    this.grid.visible = v;
  }

  select(id: number | null): void {
    if (this.selected !== null) {
      const old = this.boxes.get(this.selected);
      if (old !== undefined) setBoxSelected(old, false);
    }
    this.selected = id !== null && this.boxes.has(id) ? id : null;
    if (this.selected !== null) setBoxSelected(this.boxes.get(this.selected) as BoxOverlay, true);
  }

  /** The object whose box is first under pixel (u, v), or null. */
  pick(u: number, v: number): number | null {
    this.scene.updateMatrixWorld();
    const ndc = new Vector3((2 * u) / this.width - 1, 1 - (2 * v) / this.height, 0.5);
    const toWorld = new Matrix4().copy(this.root.matrixWorld).invert();
    const origin = this.camera.getWorldPosition(new Vector3()).applyMatrix4(toWorld);
    const through = ndc.unproject(this.camera).applyMatrix4(toWorld);
    const ray = new Ray(origin, through.sub(origin).normalize());
    let best: number | null = null;
    let bestD = Infinity;
    for (const box of this.boxes.values()) {
      const d = rayHitsBox(box, ray);
      if (d !== null && d < bestD) [best, bestD] = [box.id, d];
    }
    return best;
  }

  /** Pixel of a z-up world point in the current view, or null when it is behind the camera. */
  toPixel(p: Vector3): [number, number] | null {
    const v = p.clone().applyMatrix4(this.root.matrixWorld);
    const inCam = v.clone().applyMatrix4(this.camera.matrixWorldInverse);
    if (inCam.z >= 0) return null;
    return ndcToPixel(v.project(this.camera), this.width, this.height);
  }

  /** Where each box's name goes on screen (null: behind the camera). */
  labelPixels(): Map<number, [number, number] | null> {
    this.scene.updateMatrixWorld();
    const out = new Map<number, [number, number] | null>();
    for (const box of this.boxes.values()) out.set(box.id, this.toPixel(labelAnchor(box)));
    return out;
  }
}
