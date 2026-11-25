// The Spark adapter (ADR-033): the only file that imports @sparkjsdev/spark. One SplatMesh per piece, a child of
// the world root; one SparkRenderer in the scene sorts every piece's splats together, so pieces blend correctly.
import { SparkRenderer, SplatFileType, SplatMesh } from "@sparkjsdev/spark";
import type { Group, Matrix4, Object3D, PerspectiveCamera, Scene, WebGLRenderer } from "three";
import type { RenderBackend } from "./backend";

/** A loaded (or loading) piece: the object placed in the scene, a promise for its load, its Gaussian count. */
export interface SplatPiece {
  object: Object3D;
  ready: Promise<unknown>;
  count(): number;
}

export type PieceFactory = (url: string) => SplatPiece;

/** Pieces as Spark SplatMeshes, read as standard 3DGS .ply. */
export const sparkPieces: PieceFactory = (url) => {
  const mesh = new SplatMesh({ url, fileType: SplatFileType.PLY });
  return {
    object: mesh,
    ready: mesh.initialized,
    count: () => (mesh.isInitialized ? (mesh.packedSplats?.numSplats ?? mesh.splats?.getNumSplats() ?? 0) : 0),
  };
};

const GUARDED = Symbol("world2.projectionGuarded");

/**
 * Make camera.updateProjectionMatrix() keep the projection on this camera. The viewer builds the projection from
 * all six intrinsics (applyOpenCvCamera); three.js would rebuild a centred one from fov and aspect, losing the
 * principal point. Spark 2.4.0 does not call it on the viewer's camera (bake-off: 0 calls); this guard keeps any
 * helper or resize handler from doing so.
 */
export function guardProjection(camera: PerspectiveCamera): void {
  const c = camera as PerspectiveCamera & { [GUARDED]?: true };
  if (c[GUARDED]) return;
  c[GUARDED] = true;
  c.updateProjectionMatrix = () => undefined;
}

export interface SparkBackendOptions {
  renderer: Pick<WebGLRenderer, "render">;
  scene: Scene;
  root: Group;
  /** Stand-in pieces for tests; Spark's SplatMesh otherwise. */
  pieces?: PieceFactory;
}

export class SparkBackend implements RenderBackend {
  private readonly renderer: Pick<WebGLRenderer, "render">;
  private readonly scene: Scene;
  private readonly root: Group;
  private readonly makePiece: PieceFactory;
  private readonly pieces = new Map<number, SplatPiece>();

  constructor(opts: SparkBackendOptions) {
    this.renderer = opts.renderer;
    this.scene = opts.scene;
    this.root = opts.root;
    this.makePiece = opts.pieces ?? sparkPieces;
  }

  /** The backend for a real WebGL renderer: adds Spark's renderer (the global sort) to the scene. */
  static create(renderer: WebGLRenderer, scene: Scene, root: Group): SparkBackend {
    scene.add(new SparkRenderer({ renderer }));
    return new SparkBackend({ renderer, scene, root });
  }

  async loadPiece(url: string, id: number, opts: { hidden?: boolean } = {}): Promise<void> {
    if (this.pieces.has(id)) throw new Error(`piece ${id} is already loaded`);
    const piece = this.makePiece(url);
    piece.object.matrixAutoUpdate = false;
    piece.object.name = `piece ${id}`;
    piece.object.visible = opts.hidden !== true;
    this.pieces.set(id, piece);
    this.root.add(piece.object);
    try {
      await piece.ready;
    } catch (e) {
      this.root.remove(piece.object);
      if (this.pieces.get(id) === piece) this.pieces.delete(id);
      (piece.object as Object3D & { dispose?: () => void }).dispose?.();
      throw e;
    }
  }

  setPieceVisible(id: number, visible: boolean): void {
    this.pieceObject(id).visible = visible;
  }

  setPieceMatrix(id: number, m: Matrix4): void {
    const object = this.pieceObject(id);
    object.matrix.copy(m);
    object.matrixWorldNeedsUpdate = true;
  }

  removePiece(id: number): void {
    const object = this.pieceObject(id);
    this.root.remove(object);
    this.pieces.delete(id);
    (object as Object3D & { dispose?: () => void }).dispose?.();
  }

  render(camera: PerspectiveCamera): void {
    guardProjection(camera);
    this.renderer.render(this.scene, camera);
  }

  gaussianCount(): number {
    let n = 0;
    for (const p of this.pieces.values()) if (p.object.visible) n += p.count();
    return n;
  }

  /** The scene object of a piece (for tests and overlays). */
  pieceObject(id: number): Object3D {
    const piece = this.pieces.get(id);
    if (piece === undefined) throw new Error(`piece ${id} is not loaded`);
    return piece.object;
  }
}
