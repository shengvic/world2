// Loading an edit file (S5 Task 10, ruling 6): a `world2.edits/1` file is parsed, checked against the schema and
// bound to the bundle's scene and program hash, then its moves become a preview of pending moves. The preview
// follows S3's `apply_edits` for moves that keep an object upright and on its height: `to` sets x, y and the yaw
// (`yaw_deg`, a yaw-only `quat`, or neither: the old yaw); `by` adds `dpos` and `dyaw_deg`. Every other operation
// (remove, duplicate, add, set, a height change, a tilt, an articulated object, a malformed move) is listed as "not
// previewed here", and so is any move of an object such an operation touched (except a duplicate's source).
import { validateEdits } from "./export";
import { type EditState, type PendingMove, roundPos, roundYaw, yawDegOf } from "./state";

/** A file the viewer will not load: not JSON, not the schema, or made for another scene or program. */
export class EditFileRefused extends Error {
  override name = "EditFileRefused";
}

export const NOT_PREVIEWED_HINT =
  "These operations are not previewed here. To see them, run `world2 edit` with this file and export the edited " +
  "world with `world2 viewer export --edit <name>`.";

export interface EditFilePreview {
  name: string;
  /** The moves the viewer can show, one per object (its last pose), in ascending id. */
  moves: PendingMove[];
  /** One line per operation the viewer cannot show: `op <i>: <kind> <name> (<id>) — <reason>`. */
  unpreviewed: string[];
}

/** Heights and quaternion parts closer than this are the same (S3 writes floats; the program keeps them). */
const EPS = 1e-6;

interface Shown {
  x: number;
  y: number;
  z: number;
  yaw: number;
}

type Op = Record<string, unknown> & { op: string };

function numbers(v: unknown): number[] | null {
  return Array.isArray(v) && v.every((x) => typeof x === "number") ? (v as number[]) : null;
}

function record(v: unknown): Record<string, unknown> | null {
  return typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

/** The yaw (degrees) of a wxyz quaternion that only turns about z; a string reason otherwise. */
function quatYaw(q: number[]): number | string {
  if (q.length !== 4) return `the quat must have 4 numbers (wxyz), got ${q.length}`;
  const norm = Math.hypot(...q);
  if (!(norm >= 0.99 && norm <= 1.01)) return `the quat norm ${norm.toPrecision(6)} is outside [0.99, 1.01]`;
  const [w = 0, x = 0, y = 0, z = 0] = q.map((v) => v / norm);
  if (Math.abs(x) > EPS || Math.abs(y) > EPS) return "the quat is not a yaw about z (it tilts the object)";
  return (2 * Math.atan2(z, w) * 180) / Math.PI;
}

/** The new pose of a move, or the reason the viewer cannot show it. */
function moved(old: Shown, op: Op): Shown | string {
  const to = op.to === undefined || op.to === null ? null : record(op.to);
  const by = op.by === undefined || op.by === null ? null : record(op.by);
  if ((to === null) === (by === null)) return "a move needs exactly one of to and by";
  if (to !== null) {
    const pos = numbers(to.pos) ?? [];
    if (pos.length !== 2 && pos.length !== 3) return `to.pos must have 2 or 3 numbers, got ${pos.length}`;
    const [x = 0, y = 0, z = old.z] = pos;
    if (Math.abs(z - old.z) > EPS) return "it changes the height (z), which the preview keeps";
    const yawDeg = typeof to.yaw_deg === "number" ? to.yaw_deg : null;
    const quat = numbers(to.quat);
    if (yawDeg !== null && quat !== null) return "it gives both yaw_deg and quat";
    let yaw = old.yaw;
    if (yawDeg !== null) yaw = yawDeg;
    else if (quat !== null) {
      const q = quatYaw(quat);
      if (typeof q === "string") return q;
      yaw = q;
    }
    return { x, y, z: old.z, yaw };
  }
  const d = numbers(by?.dpos) ?? [];
  if (d.length !== 2 && d.length !== 3) return `by.dpos must have 2 or 3 numbers, got ${d.length}`;
  const [dx = 0, dy = 0, dz = 0] = d;
  if (Math.abs(dz) > EPS) return "it changes the height (z), which the preview keeps";
  const dyaw = typeof by?.dyaw_deg === "number" ? by.dyaw_deg : 0;
  return { x: old.x + dx, y: old.y + dy, z: old.z, yaw: old.yaw + dyaw };
}

const KIND_REASON: Record<string, string> = {
  remove: "removing an object is not previewed here",
  duplicate: "duplicating an object is not previewed here",
  add: "adding an object is not previewed here",
  set: "changing an object's name, class, mobility, mass or colour is not previewed here",
};

/** Parse, check and bind an edit file to `state`'s bundle; the moves to preview and the operations it cannot show. */
const LATER_UNSHOWN = "a later operation on this object is not previewed here";

export function previewEditFile(text: string, state: EditState): EditFilePreview {
  if (!state.editEnabled) {
    throw new EditFileRefused(state.editDisabledReason ?? "editing is disabled for this bundle");
  }
  let doc: unknown;
  try {
    doc = JSON.parse(text);
  } catch (e) {
    throw new EditFileRefused(`the file is not JSON: ${e instanceof Error ? e.message : String(e)}`);
  }
  const errors = validateEdits(doc);
  if (errors.length > 0) throw new EditFileRefused(`the file fails the world2.edits/1 schema: ${errors.join("; ")}`);
  const file = doc as { scene: string; name: string; base_program_sha: string; ops: Op[] };
  if (file.scene !== state.scene) {
    throw new EditFileRefused(`the file is for scene ${file.scene}; this bundle shows ${state.scene}`);
  }
  if (file.base_program_sha !== state.programSha) {
    throw new EditFileRefused(
      `the file was made for program ${file.base_program_sha}; this bundle shows program ${state.programSha}`,
    );
  }
  const shown = new Map<number, Shown>();
  /** Objects an operation the viewer cannot show has touched: their later moves cannot be shown either. */
  const tainted = new Set<number>();
  const unpreviewed: [number, string][] = [];
  /** The operation indices of each object's moves the preview showed (listed if the object is tainted later). */
  const shownOps = new Map<number, number[]>();
  /** Show one operation (a move the preview can show), or the reason it cannot. */
  const show = (op: Op, id: number | null): string | null => {
    if (op.op !== "move" || id === null) return KIND_REASON[op.op] ?? `${op.op} is not previewed here`;
    // the operation's own reason comes first; then whether an earlier one left the object's pose unknown
    const why = state.movability(id);
    if (why !== null) return why;
    const base = state.programPose(id);
    if (base === null) return "not an object of this program";
    const old = shown.get(id) ?? { x: base.pos[0], y: base.pos[1], z: base.pos[2], yaw: yawDegOf(base) };
    const next = moved(old, op);
    if (typeof next === "string") return next;
    if (tainted.has(id)) return "it follows an operation on this object that is not previewed here";
    if (!shown.has(id) && (Math.abs(base.xyzw[0]) > EPS || Math.abs(base.xyzw[1]) > EPS)) {
      return "its program rotation is not a yaw about z, which the preview cannot keep";
    }
    shown.set(id, next);
    return null;
  };
  for (const [i, op] of file.ops.entries()) {
    const id = typeof op.id === "number" ? op.id : null;
    const why = show(op, id);
    if (why === null) {
      if (id !== null) shownOps.set(id, [...(shownOps.get(id) ?? []), i]);
      continue;
    }
    unpreviewed.push([i, `op ${i}: ${id === null ? op.op : `${op.op} ${state.objectName(id)} (${id})`} — ${why}`]);
    // a duplicate leaves its source where it is; any other operation the preview cannot show leaves the object's
    // shown pose unknown, or (a `set`) keeps the pose but may change the mobility the preview reads from the
    // bundle's program, and the page's export (moves only) would drop it: the object's moves are held back too
    if (id !== null && op.op !== "duplicate") tainted.add(id);
  }
  // a move shown before a later operation the preview cannot show on the same object drops out; say so
  for (const id of tainted) {
    for (const i of shownOps.get(id) ?? []) {
      unpreviewed.push([i, `op ${i}: move ${state.objectName(id)} (${id}) — ${LATER_UNSHOWN}`]);
    }
  }
  unpreviewed.sort(([a], [b]) => a - b);
  const moves = [...shown]
    .filter(([id]) => !tainted.has(id))
    .sort(([a], [b]) => a - b)
    .map(([id, s]): PendingMove => ({ id, pos: [roundPos(s.x), roundPos(s.y)], yaw_deg: roundYaw(s.yaw) }));
  return { name: file.name, moves, unpreviewed: unpreviewed.map(([, text]) => text) };
}
