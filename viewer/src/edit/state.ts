// The edit state (S5-R6): the pending moves, one per object, with an undo stack and a draft kept in localStorage.
// Pure apart from the storage it is handed: no DOM, no three.js. The preview pose of a moved object is what S3's
// `apply_edits` gives for `to: {pos: [x, y], yaw_deg}`: the new x and y, the old z, and a yaw-only quaternion.
import type { ObjectEntry, Pose, QuatWxyz } from "../bundle/types";
import { NOT_MOVABLE } from "../ui/objects";

export const PREVIEW_NOTICE = "Preview only — not simulated. Apply with `world2 edit`.";

/** One pending move, as it goes into the export (`to: {pos: [x, y], yaw_deg}`), rounded. */
export interface PendingMove {
  id: number;
  pos: [number, number];
  yaw_deg: number;
}

/** The part of the Web Storage API the draft uses (window.localStorage fits). */
export interface EditStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export interface EditStateInit {
  scene: string;
  programSha: string;
  editEnabled: boolean;
  editDisabledReason: string | null;
  objects: readonly ObjectEntry[];
  /** The program pose of every object (the preview keeps its z). */
  poses: ReadonlyMap<number, Pose>;
  /** Returns the storage, or null; may throw (a blocked localStorage throws on access). */
  storage: () => EditStorage | null;
}

/** A move the state refuses: editing is off, the object cannot be moved, or a value is not finite. */
export class EditRefused extends Error {
  override name = "EditRefused";
}

/** Math.round on the scaled value (halves toward +infinity), never -0. */
function roundTo(v: number, scale: number): number {
  const r = Math.round(v * scale) / scale;
  return r === 0 ? 0 : r;
}

/** Position to 1e-5 m, yaw to 1e-4° (global constraints). */
export const roundPos = (v: number): number => roundTo(v, 1e5);
export const roundYaw = (v: number): number => roundTo(v, 1e4);

/** The yaw-only quaternion S3 writes for `yaw_deg` (w x y z). */
export function yawQuatWxyz(yawDeg: number): QuatWxyz {
  const half = (yawDeg * Math.PI) / 360;
  return [Math.cos(half), 0, 0, Math.sin(half)];
}

/** The yaw (degrees, about +z) of a pose's rotation. */
export function yawDegOf(pose: Pose): number {
  const [x, y, z, w] = pose.xyzw;
  return (Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) * 180) / Math.PI;
}

export class EditState {
  readonly scene: string;
  readonly programSha: string;
  readonly editEnabled: boolean;
  readonly editDisabledReason: string | null;
  /** The last storage error (null when the draft was read and written cleanly). */
  draftError: string | null = null;
  private readonly objects: Map<number, ObjectEntry>;
  private readonly poses: ReadonlyMap<number, Pose>;
  private readonly storage: () => EditStorage | null;
  /** Every move in order; the pending set is the last move of each object. Undo drops the last one. */
  private history: PendingMove[] = [];
  /** A loaded edit file (Task 10): its name and the operations it holds that the preview does not show. */
  private loadedFile: { name: string; unpreviewed: string[] } | null = null;
  /** The draft's moves while a loaded file is previewed; they come back when the preview is cleared. */
  private draftHistory: PendingMove[] = [];

  constructor(init: EditStateInit) {
    this.scene = init.scene;
    this.programSha = init.programSha;
    this.editEnabled = init.editEnabled;
    this.editDisabledReason = init.editDisabledReason;
    this.objects = new Map(init.objects.map((o) => [o.id, o]));
    this.poses = init.poses;
    this.storage = init.storage;
    if (this.editEnabled) this.history = this.readDraft();
  }

  /** The localStorage key: one draft per scene and program hash, so a draft never meets another program. */
  get draftKey(): string {
    return `world2.viewer.edits/${this.scene}/${this.programSha}`;
  }

  /** null when the object can be moved, else the reason (ruling 7). */
  movability(id: number): string | null {
    if (!this.editEnabled) return this.editDisabledReason ?? "editing is disabled for this bundle";
    const o = this.objects.get(id);
    if (o === undefined) return "not an object of this program";
    if (o.mobility === "articulated") return NOT_MOVABLE.articulated;
    if (o.source_count === 0) return NOT_MOVABLE.no_gaussians;
    return null;
  }

  /** Record a move of object `id` to (x, y) with yaw `yawDeg`, rounded; it replaces an earlier move of `id`. */
  move(id: number, x: number, y: number, yawDeg: number): PendingMove {
    const why = this.movability(id);
    const name = this.objects.get(id)?.name ?? `object ${id}`;
    if (why !== null) throw new EditRefused(`${name}: ${why}`);
    if (![x, y, yawDeg].every(Number.isFinite)) throw new EditRefused(`${name}: x, y and yaw must be finite numbers`);
    const m: PendingMove = { id, pos: [roundPos(x), roundPos(y)], yaw_deg: roundYaw(yawDeg) };
    this.history.push(m);
    this.writeDraft();
    return { ...m, pos: [...m.pos] };
  }

  /** The loaded edit file, or null when the moves are the draft's. */
  get loaded(): { name: string; unpreviewed: string[] } | null {
    return this.loadedFile === null ? null : { ...this.loadedFile, unpreviewed: [...this.loadedFile.unpreviewed] };
  }

  /**
   * Show a loaded edit file's moves in place of the draft. The draft is kept aside (and in storage, untouched);
   * moves made while the file is loaded stay out of it.
   */
  loadPreview(name: string, moves: readonly PendingMove[], unpreviewed: readonly string[]): void {
    if (this.loadedFile === null) this.draftHistory = this.history;
    this.history = moves.map((m) => ({ ...m, pos: [...m.pos] }));
    this.loadedFile = { name, unpreviewed: [...unpreviewed] };
  }

  /** Drop the loaded file's preview and bring the draft back. */
  clearPreview(): void {
    if (this.loadedFile === null) return;
    this.history = this.draftHistory;
    this.draftHistory = [];
    this.loadedFile = null;
  }

  /** Why Export is refused now (a loaded file holds operations the preview does not show), or null. */
  exportBlockedReason(): string | null {
    const n = this.loadedFile?.unpreviewed.length ?? 0;
    if (n === 0) return null;
    const ops = n === 1 ? "1 operation" : `${n} operations`;
    return `${ops} of ${this.loadedFile?.name} ${n === 1 ? "is" : "are"} not previewed here; clear the preview to export`;
  }

  /** The program pose of an object, or null when the program has none. */
  programPose(id: number): Pose | null {
    return this.poses.get(id) ?? null;
  }

  /** The object's name, or `object <id>`. */
  objectName(id: number): string {
    return this.objects.get(id)?.name ?? `object ${id}`;
  }

  /** Drop the last move; false when there is none. */
  undo(): boolean {
    if (this.history.length === 0) return false;
    this.history.pop();
    this.writeDraft();
    return true;
  }

  /** The pending moves, one per object, in ascending id. */
  get pending(): PendingMove[] {
    const last = new Map<number, PendingMove>();
    for (const m of this.history) last.set(m.id, m);
    return [...last.values()].sort((a, b) => a.id - b.id).map((m) => ({ ...m, pos: [...m.pos] }));
  }

  /** The preview pose of a moved object (new x, y and yaw; the program's z), or null when it has no move. */
  previewPose(id: number): Pose | null {
    const m = this.pending.find((p) => p.id === id);
    const base = this.poses.get(id);
    if (m === undefined || base === undefined) return null;
    const [w, x, y, z] = yawQuatWxyz(m.yaw_deg);
    return { pos: [m.pos[0], m.pos[1], base.pos[2]], xyzw: [x, y, z, w] };
  }

  /** Every preview pose, by id. */
  previewPoses(): Map<number, Pose> {
    const out = new Map<number, Pose>();
    for (const m of this.pending) {
      const p = this.previewPose(m.id);
      if (p !== null) out.set(m.id, p);
    }
    return out;
  }

  /** The pose an object shows now: its preview, else its program pose. */
  shownPose(id: number): Pose | null {
    return this.previewPose(id) ?? this.poses.get(id) ?? null;
  }

  private readDraft(): PendingMove[] {
    let text: string | null = null;
    try {
      text = this.storage()?.getItem(this.draftKey) ?? null;
    } catch (e) {
      this.draftError = `the draft could not be read: ${String(e)}`;
      return [];
    }
    if (text === null) return [];
    try {
      const raw: unknown = JSON.parse(text);
      if (!Array.isArray(raw)) return [];
      return raw.filter((m): m is PendingMove => this.isDraftMove(m));
    } catch {
      this.draftError = "the draft was not valid JSON and was ignored";
      return [];
    }
  }

  private isDraftMove(m: unknown): boolean {
    if (typeof m !== "object" || m === null) return false;
    const r = m as Record<string, unknown>;
    const pos = r.pos;
    return (
      typeof r.id === "number" &&
      this.movability(r.id) === null &&
      Array.isArray(pos) &&
      pos.length === 2 &&
      pos.every((v) => typeof v === "number" && Number.isFinite(v)) &&
      typeof r.yaw_deg === "number" &&
      Number.isFinite(r.yaw_deg)
    );
  }

  private writeDraft(): void {
    if (this.loadedFile !== null) return; // a loaded file's preview is not the draft
    try {
      this.storage()?.setItem(this.draftKey, JSON.stringify(this.history));
      this.draftError = null;
    } catch (e) {
      this.draftError = `the draft could not be saved: ${String(e)}`;
    }
  }
}
