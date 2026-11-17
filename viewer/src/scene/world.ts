// The viewer's world (S5-R3), without the page: the three.js scene, the z-up world root, the splat pieces through
// the render backend, the box and room overlays, the floor grid, the free cameras and, with a rollout track, the
// replay (S5-R4): tracked poses at a time τ, the robot marker and the robot camera; and the edit preview (S5-R6):
// previewed poses, a floor hit for dragging and a yaw handle on the selected box; and the before/after toggle (S5
// Task 10): an in-place swap to the other world of a `--with-before` bundle. main.ts wires it to the DOM.
import {
  BufferGeometry,
  Float32BufferAttribute,
  GridHelper,
  Group,
  Line,
  LineBasicMaterial,
  type Material,
  Matrix4,
  type Object3D,
  PerspectiveCamera,
  Ray,
  Scene,
  Vector3,
} from "three";
import { BundleLoadError } from "../bundle/load";
import type { LoadedBundle, PieceEntry, Pose, Track, Vec3 } from "../bundle/types";
import { FlyControl } from "../camera/fly";
import { applyFreeCamera, type FreeControl } from "../camera/free";
import { OrbitControl } from "../camera/orbit";
import {
  applyOpenCvCamera,
  fitCameraToView,
  makeWorldRoot,
  ndcToPixel,
  poseMatrix,
  type ViewFit,
  viewToRecorded,
} from "../math/conventions";
import type { RenderBackend } from "../render/backend";
import { makeRobotMarker } from "../replay/robot";
import { frameIndex, sampleTrack, type TrackSample } from "../replay/track";
import {
  type BoxOverlay,
  labelAnchor,
  makeBoxOverlay,
  makeRoomOutline,
  rayHitsBox,
  SELECTED_COLOUR,
  setBoxSelected,
  setPose,
} from "./overlays";
import { planSwap } from "./swap";

export type CameraMode = "orbit" | "fly" | "robot";

/** Splat pieces loading at once (B-I2: a pool, so a world of many objects does not open every request together). */
export const PIECE_POOL = 8;

interface StagedPiece {
  piece: PieceEntry;
  key: number;
  ok: boolean;
}

/** Deliberate overlay faults for the geometry check's negative case (overlays only, never the splat). */
export type OverlayFault = "yaw-sign" | "offset-5cm";

/** A drawn box corner: object id, corner index in `box_corners` order, pixel, and depth along the view axis. */
export interface DrawnCorner {
  id: number;
  k: number;
  px: [number, number];
  depth: number;
}

/** A pose with a fault applied (ruling 20): +5 cm on world x, or the quaternion's z component negated. */
export function faultPose(pose: Pose, fault: OverlayFault | null): Pose {
  if (fault === "offset-5cm") return { pos: [pose.pos[0] + 0.05, pose.pos[1], pose.pos[2]], xyzw: pose.xyzw };
  if (fault === "yaw-sign") return { pos: pose.pos, xyzw: [pose.xyzw[0], pose.xyzw[1], -pose.xyzw[2], pose.xyzw[3]] };
  return pose;
}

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
  /** The rollout being replayed, and its poses at the current time. */
  track: Track | null = null;
  sample: TrackSample | null = null;
  /** The time last applied (the robot camera snaps it to a frame; a switch back to a free camera restores it). */
  private tau = 0;
  robotMarker: Group;
  /** The robot camera's fit into the canvas (null in the free cameras). */
  fit: ViewFit | null = null;
  fault: OverlayFault | null = null;
  private room: Group | null = null;
  private floor: [number, number][] = [];
  private programPoses = new Map<number, Pose>();
  /**
   * The drawn splat pieces: object id → backend key and file, as the bundle names it (the toggle keeps a piece whose
   * file is the same). Every load gets a fresh key, so a new world's piece loads beside the old one of the same id.
   */
  private pieces = new Map<number, { key: number; file: string }>();
  private nextKey = 0;
  /** Piece loads started since the page opened (the test hook reports it: a kept piece is not loaded again). */
  pieceLoads = 0;
  /** Edit preview poses (S5-R6): they win over the replayed and the program pose. */
  private preview = new Map<number, Pose>();
  /** The yaw handle: a line from the top centre of the box it is attached to along the object's +x. */
  readonly handle: Line<BufferGeometry, LineBasicMaterial>;
  private handleOn: number | null = null;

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
    this.robotMarker = makeRobotMarker();
    this.robotMarker.visible = false;
    this.root.add(this.robotMarker);
    const hg = new BufferGeometry();
    hg.setAttribute("position", new Float32BufferAttribute([0, 0, 0, 1, 0, 0], 3));
    this.handle = new Line(hg, new LineBasicMaterial({ color: SELECTED_COLOUR.clone() }));
    this.handle.name = "yaw handle";
    this.handle.visible = false;
    this.backend = opts.backend(this.scene, this.root);
    this.orbit = OrbitControl.framing([]);
    this.applyCamera();
  }

  get control(): FreeControl {
    return this.mode === "fly" && this.fly !== null ? this.fly : this.orbit;
  }

  /** The replayed frame (0 without a track). */
  get frame(): number {
    return this.sample?.k ?? 0;
  }

  /** Load the bundle's pieces and overlays; frame the floor. */
  async load(loaded: LoadedBundle): Promise<void> {
    const staged = await this.stagePieces(loaded, loaded.bundle.pieces);
    this.commitPieces([], staged);
    this.buildOverlays(loaded);
    this.reset();
  }

  /**
   * Show another world of the bundle in place (the before/after toggle, ruling 4): pieces whose file is the same
   * stay loaded, the rest are removed or loaded; the overlays are rebuilt; the camera is kept; the edit preview and
   * the yaw handle are cleared; the selection is kept when the object exists in the new world. The track is
   * dropped: the caller sets the new world's track (setTrack). The new pieces load hidden, all at once, before
   * anything old goes; if any fails, they are all removed and the old world stays as it was (B-I1).
   */
  async swap(loaded: LoadedBundle): Promise<void> {
    const plan = planSwap(this.loadedPieceMap(), loaded.bundle.pieces);
    const staged = await this.stagePieces(loaded, plan.load);
    // from here on nothing awaits: the old world is replaced in one step
    this.commitPieces(plan.drop, staged);
    const selected = this.selected;
    this.select(null);
    this.showHandle(null);
    this.disposeOverlays();
    this.buildOverlays(loaded);
    this.preview.clear();
    this.track = null;
    this.sample = null;
    this.select(selected);
    this.applyPoses();
    this.applyCamera();
  }

  /** The drawn pieces, id and file, in load order. */
  loadedPieces(): [number, string][] {
    return [...this.pieces].map(([id, p]) => [id, p.file]);
  }

  private loadedPieceMap(): Map<number, string> {
    return new Map([...this.pieces].map(([id, p]) => [id, p.file]));
  }

  /**
   * Load pieces hidden, at most PIECE_POOL at a time, each placed by its program pose as it resolves (B-I2). On any
   * failure every piece loaded here is removed and one BundleLoadError names each failed file.
   */
  private async stagePieces(loaded: LoadedBundle, pieces: readonly PieceEntry[]): Promise<StagedPiece[]> {
    const poses = new Map(loaded.program.objects.map((o) => [o.id, o.pose]));
    const staged: StagedPiece[] = pieces.map((piece) => ({ piece, key: this.nextKey++, ok: false }));
    const failed: string[] = [];
    let next = 0;
    const worker = async (): Promise<void> => {
      for (let i = next++; i < staged.length; i = next++) {
        const s = staged[i] as StagedPiece;
        this.pieceLoads += 1;
        try {
          await this.backend.loadPiece(new URL(s.piece.file, loaded.base).href, s.key, { hidden: true });
        } catch (e) {
          failed.push(`${s.piece.file} (${e instanceof Error ? e.message : String(e)})`);
          continue;
        }
        s.ok = true;
        const pose = poses.get(s.piece.id);
        this.backend.setPieceMatrix(s.key, s.piece.id === -1 || pose === undefined ? new Matrix4() : poseMatrix(pose));
      }
    };
    await Promise.all(Array.from({ length: Math.min(PIECE_POOL, staged.length) }, worker));
    if (failed.length > 0) {
      for (const s of staged) if (s.ok) this.backend.removePiece(s.key);
      throw new BundleLoadError(`refused: splat pieces did not load: ${failed.join("; ")}`);
    }
    return staged;
  }

  /** Drop the old pieces and show the staged ones, in one synchronous step (keeps the sequential load order). */
  private commitPieces(drop: readonly number[], staged: readonly StagedPiece[]): void {
    for (const id of drop) {
      const old = this.pieces.get(id);
      if (old === undefined) continue;
      this.backend.removePiece(old.key);
      this.pieces.delete(id);
    }
    for (const s of staged) {
      this.backend.setPieceVisible(s.key, true);
      this.pieces.set(s.piece.id, { key: s.key, file: s.piece.file });
    }
  }

  /** Take the box, room and robot overlays out of the scene and free their geometry and materials (B-M4). */
  private disposeOverlays(): void {
    const free = (o: Object3D): void =>
      o.traverse((n) => {
        const line = n as Object3D & { geometry?: BufferGeometry; material?: Material };
        line.geometry?.dispose();
        line.material?.dispose();
      });
    for (const box of this.boxes.values()) {
      this.boxLayer.remove(box.poseNode);
      free(box.poseNode);
    }
    this.boxes.clear();
    this.programPoses.clear();
    if (this.room !== null) {
      this.root.remove(this.room);
      free(this.room);
      this.room = null;
    }
    this.root.remove(this.robotMarker);
    free(this.robotMarker);
  }

  /** The program's boxes, room outline, floor and robot marker. */
  private buildOverlays(loaded: LoadedBundle): void {
    for (const o of loaded.program.objects) {
      this.programPoses.set(o.id, o.pose);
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
    this.root.remove(this.robotMarker);
    this.robotMarker = makeRobotMarker(loaded.program.robots[0]);
    this.robotMarker.visible = false;
    this.root.add(this.robotMarker);
  }

  /** Replay a rollout (null: none), from its first frame. */
  setTrack(track: Track | null): void {
    this.track = track;
    this.sample = null;
    if (track === null) {
      if (this.mode === "robot") this.setMode("orbit");
      this.robotMarker.visible = false;
      this.applyPoses();
      return;
    }
    this.applyTime(track.t[0] as number);
  }

  /**
   * Pose every box, tracked splat piece and the robot at time τ of the track (ruling 21). In the robot camera the
   * poses snap to the frame at or before τ, the frame whose recorded camera is shown (B-M3): the recorded cameras
   * are whole frames, so the boxes and pieces must not move between them while the view stays still.
   */
  applyTime(tau: number): void {
    if (this.track === null) return;
    this.tau = tau;
    const t = this.track.t;
    this.sample = sampleTrack(this.track, this.mode === "robot" ? (t[frameIndex(t, tau)] as number) : tau);
    this.applyPoses();
    this.applyCamera();
  }

  setOverlayFault(fault: OverlayFault | null): void {
    this.fault = fault;
    this.applyPoses();
  }

  /** Show these edit preview poses (the rest go back to the replayed or the program pose). */
  setPreview(poses: ReadonlyMap<number, Pose>): void {
    this.preview = new Map(poses);
    this.applyPoses();
  }

  /** The pose an object is drawn at now: edit preview, else replayed, else program. */
  shownPose(id: number): Pose | null {
    const preview = this.preview.get(id);
    if (preview !== undefined) return preview;
    const sample = this.sample;
    const j = this.track?.objectIds.indexOf(id) ?? -1;
    const tracked = sample !== null && j >= 0 ? sample.objects[j] : undefined;
    return tracked ?? this.programPoses.get(id) ?? null;
  }

  private applyPoses(): void {
    const tracked = new Map<number, Pose>();
    const sample = this.sample;
    if (this.track !== null && sample !== null) {
      this.track.objectIds.forEach((id, j) => {
        const pose = sample.objects[j];
        if (pose !== undefined) tracked.set(id, pose);
      });
    }
    for (const box of this.boxes.values()) {
      const pose = this.preview.get(box.id) ?? tracked.get(box.id) ?? this.programPoses.get(box.id);
      if (pose !== undefined) setPose(box.poseNode, faultPose(pose, this.fault));
    }
    for (const [id, piece] of this.pieces) {
      if (id === -1) continue;
      const pose = this.preview.get(id) ?? tracked.get(id) ?? this.programPoses.get(id);
      if (pose !== undefined) this.backend.setPieceMatrix(piece.key, poseMatrix(pose));
    }
    if (sample !== null) {
      setPose(this.robotMarker, sample.robot);
      this.robotMarker.visible = this.mode !== "robot";
    }
  }

  /** Back to the orbit camera framing the floor. */
  reset(): void {
    this.orbit = OrbitControl.framing(this.floor);
    this.fly = null;
    this.mode = "orbit";
    this.applyCamera();
  }

  /** Switch camera; the robot camera needs a track. */
  setMode(mode: CameraMode): void {
    if (mode === this.mode) return;
    if (mode === "robot" && this.track === null) return;
    if (mode === "fly") {
      this.fly = FlyControl.from(this.orbit.eye(), this.orbit.target, this.orbit.fovDeg);
    } else if (mode === "orbit" && this.mode === "fly" && this.fly !== null) {
      // orbit about the point the fly camera was looking at, at the same distance
      const f = this.fly.forward();
      const r = this.orbit.radius;
      const p = this.fly.position;
      const target: Vec3 = [p[0] + r * f[0], p[1] + r * f[1], p[2] + r * f[2]];
      this.orbit = new OrbitControl(target, r, (this.fly.yaw * 180) / Math.PI + 180, (-this.fly.pitch * 180) / Math.PI);
      this.orbit.fovDeg = this.fly.fovDeg;
    }
    this.mode = mode;
    // the robot camera snaps the poses to a frame and a free camera interpolates them: sample τ again
    if (this.track !== null && this.sample !== null) {
      this.applyTime(this.tau);
      return;
    }
    this.applyCamera();
  }

  /** Orbit: turn. Fly: look. Robot: nothing (the recorded camera). */
  drag(dx: number, dy: number): void {
    if (this.mode === "robot") return;
    if (this.mode === "fly" && this.fly !== null) this.fly.look(dx, dy);
    else this.orbit.drag(dx, dy);
    this.applyCamera();
  }

  /** Orbit: dolly. Fly: zoom (field of view). */
  wheel(dy: number): void {
    if (this.mode === "robot") return;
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
    const cam = this.mode === "robot" && this.sample !== null ? this.track?.cameras[this.sample.k] : undefined;
    if (cam !== undefined) {
      // the recorded camera of the frame at or before τ, fitted into the canvas (S5-A9 compares in its pixels)
      this.fit = fitCameraToView(cam, this.width, this.height);
      applyOpenCvCamera(this.camera, this.fit.camera);
      return;
    }
    this.fit = null;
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

  /** The ray through pixel (u, v), in the z-up world. */
  private rayAt(u: number, v: number): Ray {
    this.scene.updateMatrixWorld();
    const ndc = new Vector3((2 * u) / this.width - 1, 1 - (2 * v) / this.height, 0.5);
    const toWorld = new Matrix4().copy(this.root.matrixWorld).invert();
    const origin = this.camera.getWorldPosition(new Vector3()).applyMatrix4(toWorld);
    const through = ndc.unproject(this.camera).applyMatrix4(toWorld);
    return new Ray(origin, through.sub(origin).normalize());
  }

  /** Where the ray through pixel (u, v) meets the horizontal plane at height z (world x, y), or null. */
  floorHit(u: number, v: number, z: number): [number, number] | null {
    const ray = this.rayAt(u, v);
    const dz = ray.direction.z;
    if (Math.abs(dz) < 1e-9) return null;
    const s = (z - ray.origin.z) / dz;
    if (s <= 0) return null;
    return [ray.origin.x + s * ray.direction.x, ray.origin.y + s * ray.direction.y];
  }

  /** Attach the yaw handle to object `id`'s box (null: hide it). */
  showHandle(id: number | null): void {
    this.handle.removeFromParent();
    const box = id === null ? undefined : this.boxes.get(id);
    this.handleOn = box === undefined ? null : box.id;
    this.handle.visible = box !== undefined;
    if (box === undefined) return;
    const [sx, sy, sz] = box.size;
    const top = sz / 2;
    const reach = Math.max(sx, sy) / 2 + 0.25;
    const pos = this.handle.geometry.getAttribute("position") as Float32BufferAttribute;
    pos.setXYZ(0, 0, 0, top);
    pos.setXYZ(1, reach, 0, top);
    pos.needsUpdate = true;
    this.handle.geometry.computeBoundingSphere();
    box.poseNode.add(this.handle);
  }

  /** The canvas pixel of the yaw handle's tip, or null when it is hidden or behind the camera. */
  handleTipPx(): [number, number] | null {
    if (this.fit !== null) return null;
    const tip = this.handleTip();
    return tip === null ? null : this.toPixel(tip);
  }

  /** The world height of the yaw handle (the box top, where it is drawn), or null when it is hidden. */
  handleTipZ(): number | null {
    return this.handleTip()?.z ?? null;
  }

  /** The yaw handle's tip, a z-up world point, or null when it is hidden. */
  private handleTip(): Vector3 | null {
    if (this.handleOn === null) return null;
    const box = this.boxes.get(this.handleOn);
    if (box === undefined) return null;
    this.scene.updateMatrixWorld();
    const pos = this.handle.geometry.getAttribute("position");
    return new Vector3(pos.getX(1), pos.getY(1), pos.getZ(1)).applyMatrix4(box.poseNode.matrix);
  }

  /** The object whose box is first under pixel (u, v), or null. */
  pick(u: number, v: number): number | null {
    const ray = this.rayAt(u, v);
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

  /**
   * Ruling 20: every drawn box corner, read from the LineSegments' own position vertices through matrixWorld and the
   * active camera, in the recorded camera's pixels in the robot camera (else canvas pixels).
   */
  cornersPx(): DrawnCorner[] {
    this.applyCamera();
    this.scene.updateMatrixWorld(true);
    const fit = this.fit ?? { s: 1, ox: 0, oy: 0 };
    const out: DrawnCorner[] = [];
    for (const box of this.boxes.values()) {
      const pos = box.lines.geometry.getAttribute("position");
      for (let k = 0; k < pos.count; k += 1) {
        const v = new Vector3(pos.getX(k), pos.getY(k), pos.getZ(k)).applyMatrix4(box.lines.matrixWorld);
        const depth = -v.clone().applyMatrix4(this.camera.matrixWorldInverse).z;
        const px = viewToRecorded(ndcToPixel(v.project(this.camera), this.width, this.height), fit);
        out.push({ id: box.id, k, px, depth });
      }
    }
    return out;
  }

  /** Where each box's name goes on screen (null: behind the camera). */
  labelPixels(): Map<number, [number, number] | null> {
    this.scene.updateMatrixWorld();
    const out = new Map<number, [number, number] | null>();
    for (const box of this.boxes.values()) out.set(box.id, this.toPixel(labelAnchor(box)));
    return out;
  }
}
