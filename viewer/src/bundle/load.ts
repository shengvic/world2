// The bundle loader. It fetches bundle.json, program.json and tracks, checks their schema, and is the only
// place where a quaternion changes order: the files hold w x y z, three.js takes x y z w (spec §5.3).
// Errors are BundleLoadError with a plain-text message the page shows as text.
import type {
  BundleJson,
  LoadedBundle,
  Pose,
  Program,
  QuatXyzw,
  RawPose,
  RawProgram,
  RawTrack,
  RolloutEntry,
  Track,
  Vec3,
} from "./types";

export const BUNDLE_SCHEMA = "world2.viewer-bundle/1";
export const TRACK_SCHEMA = "world2.viewer-track/1";

export type Fetcher = (url: string) => Promise<Response>;

export class BundleLoadError extends Error {
  override name = "BundleLoadError";
}

/** The one reorder: position and a w x y z quaternion → a pose with an x y z w quaternion. */
export function poseFromWxyz(pos: readonly number[], wxyz: readonly number[]): Pose {
  if (pos.length !== 3 || wxyz.length !== 4) {
    throw new BundleLoadError(
      `a pose needs 3 position numbers and 4 quaternion numbers, got ${pos.length} and ${wxyz.length}`,
    );
  }
  const [w, x, y, z] = wxyz as [number, number, number, number];
  const xyzw: QuatXyzw = [x, y, z, w];
  return { pos: [...pos] as Vec3, xyzw };
}

/** A recorded 7-number pose (x y z, then w x y z), as in a track's obj_pose and robot_base. */
export function poseFrom7(p: readonly number[]): Pose {
  if (p.length !== 7) throw new BundleLoadError(`a recorded pose has 7 numbers, got ${p.length}`);
  return poseFromWxyz(p.slice(0, 3), p.slice(3, 7));
}

function rawPose(p: RawPose): Pose {
  return poseFromWxyz(p.pos, p.quat);
}

async function fetchJson(base: string, rel: string, fetcher: Fetcher): Promise<unknown> {
  const url = new URL(rel, base).href;
  let res: Response;
  try {
    res = await fetcher(url);
  } catch (e) {
    throw new BundleLoadError(`could not fetch ${rel} from ${url}: ${e instanceof Error ? e.message : String(e)}`);
  }
  if (!res.ok) {
    const hint =
      rel === "bundle.json"
        ? " A folder without bundle.json is not a bundle, or its export did not finish; export it with `world2 viewer export`."
        : "";
    throw new BundleLoadError(`${rel} is missing at ${url} (HTTP ${res.status} ${res.statusText}).${hint}`.trim());
  }
  try {
    return await res.json();
  } catch (e) {
    throw new BundleLoadError(`${rel} at ${url} is not valid JSON: ${e instanceof Error ? e.message : String(e)}`);
  }
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function checkBundle(raw: unknown): BundleJson {
  if (!isObject(raw)) throw new BundleLoadError("bundle.json is not a JSON object");
  if (raw.schema !== BUNDLE_SCHEMA) {
    throw new BundleLoadError(
      `bundle.json has schema ${JSON.stringify(raw.schema)}; this viewer reads ${BUNDLE_SCHEMA}`,
    );
  }
  for (const key of ["pieces", "objects", "rollouts"]) {
    if (!Array.isArray(raw[key])) throw new BundleLoadError(`bundle.json: ${key} is not a list`);
  }
  if (typeof raw.program !== "string") throw new BundleLoadError("bundle.json: program is not a file name");
  // a two-world bundle shows an edited world, which is not edited again in the page (export sets it false)
  if (raw.worlds !== undefined && raw.worlds !== null && raw.edit_enabled === true) {
    throw new BundleLoadError(
      "bundle.json: worlds holds two worlds, but edit_enabled is true; a two-world bundle is not edited",
    );
  }
  return raw as unknown as BundleJson;
}

function checkPose(p: unknown, rel: string, where: string): void {
  if (!isObject(p) || !Array.isArray(p.pos) || !Array.isArray(p.quat)) {
    throw new BundleLoadError(`${rel}: ${where}.pose is missing or lacks the pos and quat lists`);
  }
}

/** The program file `rel`: every pose the viewer reorders, and the room it draws, are there. */
function toProgram(raw: unknown, rel: string): Program {
  if (!isObject(raw) || !Array.isArray(raw.objects)) throw new BundleLoadError(`${rel} has no objects list`);
  for (const [i, o] of raw.objects.entries()) checkPose(isObject(o) ? o.pose : undefined, rel, `objects[${i}]`);
  if (raw.robots !== undefined && raw.robots !== null) {
    if (!Array.isArray(raw.robots)) throw new BundleLoadError(`${rel}: robots is not a list`);
    for (const [i, r] of raw.robots.entries()) checkPose(isObject(r) ? r.pose : undefined, rel, `robots[${i}]`);
  }
  if (!isObject(raw.room)) throw new BundleLoadError(`${rel}: room is missing or not an object`);
  for (const key of ["floor_polygon", "walls"]) {
    if (!Array.isArray(raw.room[key])) throw new BundleLoadError(`${rel}: room.${key} is missing or not a list`);
  }
  const p = raw as unknown as RawProgram;
  return {
    version: p.version,
    objects: p.objects.map((o) => ({ ...o, pose: rawPose(o.pose) })),
    robots: (p.robots ?? []).map((r) => ({ ...r, pose: rawPose(r.pose) })),
    room: p.room,
  };
}

function directory(base: string | URL): string {
  const href = new URL(base).href;
  return href.endsWith("/") ? href : `${href}/`;
}

/** Load a bundle folder served at `base`. */
export async function loadBundle(base: string | URL, fetcher: Fetcher = (u) => fetch(u)): Promise<LoadedBundle> {
  const dir = directory(base);
  const bundle = checkBundle(await fetchJson(dir, "bundle.json", fetcher));
  const program = toProgram(await fetchJson(dir, bundle.program, fetcher), bundle.program);
  const notes: string[] = [];
  if (bundle.rollouts_note !== null) notes.push(bundle.rollouts_note);
  if (!bundle.edit_enabled && bundle.edit_disabled_reason !== null) notes.push(bundle.edit_disabled_reason);
  return { base: dir, bundle, program, notes };
}

/**
 * Load one world of a bundle that holds both worlds of an edit (`worlds`, `--with-before`): the same bundle with
 * that world's fields in place of the top level's, and its program. The after world is the top level itself.
 */
export async function loadWorld(
  loaded: LoadedBundle,
  side: "before" | "after",
  fetcher: Fetcher = (u) => fetch(u),
): Promise<LoadedBundle> {
  const worlds = loaded.bundle.worlds;
  if (worlds === undefined || worlds === null) throw new BundleLoadError("this bundle holds one world only");
  const block = worlds[side];
  if (!isObject(block) || typeof block.program !== "string" || !Array.isArray(block.pieces)) {
    throw new BundleLoadError(`bundle.json: worlds.${side} is not a world block`);
  }
  const bundle = { ...loaded.bundle, ...block };
  const program = toProgram(await fetchJson(loaded.base, block.program, fetcher), block.program);
  return { base: loaded.base, bundle, program, notes: loaded.notes };
}

/** Load one rollout track of a bundle; every recorded pose is reordered here. */
export async function loadTrack(
  base: string | URL,
  entry: RolloutEntry,
  fetcher: Fetcher = (u) => fetch(u),
): Promise<Track> {
  const raw = await fetchJson(directory(base), entry.file, fetcher);
  if (!isObject(raw) || raw.schema !== TRACK_SCHEMA) {
    const got = isObject(raw) ? JSON.stringify(raw.schema) : "no object";
    throw new BundleLoadError(`${entry.file} has schema ${got}; this viewer reads ${TRACK_SCHEMA}`);
  }
  const rel = entry.file;
  for (const key of ["t", "object_ids", "obj_pose", "robot_base", "cameras"]) {
    if (!Array.isArray(raw[key])) throw new BundleLoadError(`${rel}: ${key} is missing or not a list`);
  }
  const n = (raw.t as unknown[]).length;
  for (const key of ["obj_pose", "robot_base"]) {
    const got = (raw[key] as unknown[]).length;
    if (got !== n) throw new BundleLoadError(`${rel}: ${key} has ${got} frames, but t has ${n}`);
  }
  const ids = (raw.object_ids as unknown[]).length;
  (raw.obj_pose as unknown[]).forEach((frame, k) => {
    if (!Array.isArray(frame) || frame.length !== ids) {
      throw new BundleLoadError(`${rel}: obj_pose[${k}] is not a list of ${ids} poses (one per object_ids entry)`);
    }
  });
  const tr = raw as unknown as RawTrack;
  return {
    name: entry.name,
    t: tr.t,
    objectIds: tr.object_ids,
    objPose: tr.obj_pose.map((frame) => frame.map(poseFrom7)),
    robotBase: tr.robot_base.map(poseFrom7),
    action: tr.action,
    blocked: tr.blocked,
    cameras: tr.cameras,
    events: tr.events,
    meta: tr.meta,
  };
}
