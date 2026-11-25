// The before/after toggle (S5 Task 10, ruling 4), as pure plans: which splat pieces to drop, load and keep when the
// page swaps one world of a `--with-before` bundle for the other, and which track to show afterwards. World.swap
// and main.ts carry them out.
import type { PieceEntry, RolloutEntry } from "../bundle/types";

export interface SwapPlan {
  /** Loaded piece ids whose id and file are the same in the new world: they stay loaded. */
  keep: number[];
  /** Loaded piece ids to remove (gone, or another file under the same id), ascending. */
  drop: number[];
  /** Pieces of the new world to load, in its order. */
  load: PieceEntry[];
}

/** The plan from the loaded pieces (id → file, as the bundle names it) to the pieces of the new world. */
export function planSwap(current: ReadonlyMap<number, string>, next: readonly PieceEntry[]): SwapPlan {
  const wanted = new Map(next.map((p) => [p.id, p.file]));
  const keep: number[] = [];
  const drop: number[] = [];
  for (const [id, file] of current) (wanted.get(id) === file ? keep : drop).push(id);
  keep.sort((a, b) => a - b);
  drop.sort((a, b) => a - b);
  const load = next.filter((p) => current.get(p.id) !== p.file);
  return { keep, drop, load };
}

const DRIVE_ORIGINS: ReadonlySet<RolloutEntry["origin"]> = new Set(["edit-drive-before", "edit-drive-after"]);

/**
 * The track to show after a toggle. A drive clip gives way to the new world's drive clip at the same frame, clamped
 * to that clip; any other track (or none) to the new world's first track at frame 0. Null when it has none.
 */
export function nextTrack(
  current: { origin: RolloutEntry["origin"]; frame: number } | null,
  rollouts: readonly RolloutEntry[],
): { name: string; frame: number } | null {
  if (current !== null && DRIVE_ORIGINS.has(current.origin)) {
    const drive = rollouts.find((r) => DRIVE_ORIGINS.has(r.origin));
    if (drive !== undefined) return { name: drive.name, frame: Math.max(0, Math.min(current.frame, drive.frames - 1)) };
  }
  const first = rollouts[0];
  return first === undefined ? null : { name: first.name, frame: 0 };
}
