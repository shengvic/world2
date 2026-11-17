// The render backend (ruling 4, ADR-033). The viewer reaches the splat library only through this interface; one
// adapter file implements it and is the only file that imports the library (today src/render/spark.ts).
//
// Frames: a piece is a splat file in its own frame (bundle.json pieces: the background in the world frame, an
// object in its own frame). Its matrix places it inside the z-up world root as recorded (math/conventions.ts);
// the camera is a child of that root, posed and projected by applyOpenCvCamera.
import type { Matrix4, PerspectiveCamera } from "three";

export interface RenderBackend {
  /**
   * Load one splat piece (a .ply URL) under `id`, a key the caller chooses (the world uses one per load, so a new
   * world's piece can load beside the old one with the same object id). Resolves once it can be drawn; on failure
   * nothing of it is left in the scene. `hidden`: load it undrawn and uncounted until setPieceVisible (a staged swap).
   */
  loadPiece(url: string, id: number, opts?: { hidden?: boolean }): Promise<void>;
  /** Draw (and count) a loaded piece, or not. */
  setPieceVisible(id: number, visible: boolean): void;
  /** Place a piece: its matrix inside the world root (piece frame → z-up world). Taken whole, every frame if need be. */
  setPieceMatrix(id: number, m: Matrix4): void;
  /** Take a loaded piece out of the scene and free it; its id can be loaded again (the before/after toggle). */
  removePiece(id: number): void;
  /** Draw one frame from the viewer's camera. Never rebuilds the camera's projection. */
  render(camera: PerspectiveCamera): void;
  /** Gaussians in the visible pieces loaded so far (a hidden, staged piece is not counted). */
  gaussianCount(): number;
}
