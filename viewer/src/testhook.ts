// The test hook (ruling 19), present only when the page URL has ?test=1: state() and ready (Task 5), then the
// replay and the geometry check (Task 6): seek(frame), boxCornersPx() and setOverlayFault(kind).
import type { DrawnCorner, OverlayFault } from "./scene/world";

export type { DrawnCorner, OverlayFault };

export interface ViewerState {
  scene: string;
  program_sha: string;
  /** The replayed frame (0-based; 0 without a rollout). */
  frame: number;
  rollout: string | null;
  camera: string;
  pending: unknown[];
  /** The world shown, for a bundle with both worlds of an edit (Task 10); null otherwise. */
  world: "before" | "after" | null;
  /** Gaussians the render backend reports for the loaded pieces (the header shows the same number). */
  gaussians: number;
  /** Splat piece loads started since the page opened (a piece the toggle keeps is not loaded again). */
  piece_loads: number;
}

export interface TestHook {
  state(): ViewerState;
  ready: Promise<void>;
  /** Pause on frame k of the loaded rollout (exactly t[k]); resolves after that frame has been drawn. */
  seek(frame: number): Promise<void>;
  /** Ruling 20: the drawn box corners in the current view, in recorded-camera pixels in the robot camera. */
  boxCornersPx(): { frame: number; corners: DrawnCorner[] };
  /** Move the box overlays by a deliberate fault (null: none); the splat stays where it is. */
  setOverlayFault(kind: OverlayFault | null): void;
}

declare global {
  interface Window {
    __world2?: TestHook;
  }
}

export function testMode(href: string): boolean {
  return new URL(href).searchParams.get("test") === "1";
}

/** Install the hook on `win` when the page was opened with ?test=1. */
export function installTestHook(win: Window, hook: TestHook): void {
  if (testMode(win.location.href)) win.__world2 = hook;
}
