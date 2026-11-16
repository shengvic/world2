// The test hook (ruling 19), present only when the page URL has ?test=1. Task 5 gives state() and ready;
// replay and the corner check add their members later.
export interface ViewerState {
  scene: string;
  program_sha: string;
  frame: number;
  rollout: string | null;
  camera: string;
  pending: unknown[];
  /** Gaussians the render backend reports for the loaded pieces (the header shows the same number). */
  gaussians: number;
}

export interface TestHook {
  state(): ViewerState;
  ready: Promise<void>;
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
