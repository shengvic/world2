// The render backend (ruling 4, ADR-033). The viewer reaches the splat library only through this interface; one
// adapter file implements it and is the only file that imports the library (today src/render/spark.ts).
//
// Frames: a piece is a splat file in its own frame (bundle.json pieces: the background in the world frame, an
// object in its own frame). Its matrix places it inside the z-up world root as recorded (math/conventions.ts);
// the camera is a child of that root, posed and projected by applyOpenCvCamera.
import type { Matrix4, PerspectiveCamera } from "three";

export interface RenderBackend {
  /** Load one splat piece (a .ply URL) under `id` (-1 is the background). Resolves once it can be drawn. */
  loadPiece(url: string, id: number): Promise<void>;
  /** Place a piece: its matrix inside the world root (piece frame → z-up world). Taken whole, every frame if need be. */
  setPieceMatrix(id: number, m: Matrix4): void;
  /** Take a loaded piece out of the scene and free it; its id can be loaded again (the before/after toggle). */
  removePiece(id: number): void;
  /** Draw one frame from the viewer's camera. Never rebuilds the camera's projection. */
  render(camera: PerspectiveCamera): void;
  /** Gaussians in the pieces loaded so far. */
  gaussianCount(): number;
}
