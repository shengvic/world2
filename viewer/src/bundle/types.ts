// The bundle as written by the Python exporter (`world2.viewer-bundle/1`, src/world2/viewer/bundle.py, ADR-032),
// and the shapes the loader turns it into. Raw* types keep the repo's conventions (z-up, OpenCV cameras, wxyz);
// the loaded types differ only in the quaternion, which the loader reorders to xyzw (spec §5.3).

export type Vec3 = [number, number, number];
/** w x y z, as every file of the repo stores it. */
export type QuatWxyz = [number, number, number, number];
/** x y z w, as three.js takes it. Only the loader produces this. */
export type QuatXyzw = [number, number, number, number];

// --- bundle.json (mirrors the pydantic models field for field) ---------------------------------------

export interface SplatBlock {
  source_count: number;
  count: number;
  max_gaussians: number | null;
  sh_degree: number;
  sh_degree_source: number;
}

export interface PieceEntry {
  id: number; // -1 = background
  file: string;
  count: number;
}

export interface ObjectEntry {
  id: number;
  name: string;
  cls: string;
  cls_source: string;
  cls_confidence: number | null;
  mobility: string;
  source_count: number;
  count: number;
  drawn: boolean;
  movable: boolean;
  not_movable_reason: "articulated" | "no_gaussians" | null;
}

export interface RolloutEntry {
  name: string;
  file: string;
  frames: number;
  blocked_steps: number;
  program_sha_recorded: string;
  program_sha_form: string;
  media: string | null;
  origin: "rollouts" | "edit-drive-before" | "edit-drive-after";
}

export interface LabelsBlock {
  file: string;
  labels_program_sha: string;
}

export interface ViewerBlock {
  files: Record<string, string>;
  lock_sha256: string;
  build_commit: string;
  build_dirty: boolean;
}

export interface EditSource {
  name: string;
  edits_sha: string;
  base_program_sha: string;
  program_before_sha: string;
  program_after_sha: string;
  program_after_sha_recorded: string;
}

export interface SourceBlock {
  proxy_manifest_sha: string;
  rollouts_manifest_sha: string | null; // null: an edited bundle (reads no rollouts stage)
  name_objects_manifest_sha: string | null;
  edit: EditSource | null;
  commit: string;
}

/** One world of a `--with-before` bundle: the fields of the top level that differ between the two worlds. */
export interface WorldBlock {
  program: string;
  program_sha: string;
  labels: LabelsBlock | null;
  labels_status: string;
  splat: SplatBlock;
  pieces: PieceEntry[];
  objects: ObjectEntry[];
  rollouts: RolloutEntry[];
  rollouts_note: string | null;
}

/** Both worlds of an edit (`--edit NAME --with-before`); `after` repeats the top level. */
export interface WorldsBlock {
  before: WorldBlock;
  after: WorldBlock;
}

export interface BundleJson {
  schema: "world2.viewer-bundle/1";
  scene: string;
  program: string;
  program_sha: string;
  labels: LabelsBlock | null;
  labels_status: string; // applied | no_naming_stage | refused: <reason>
  splat: SplatBlock;
  pieces: PieceEntry[];
  objects: ObjectEntry[];
  rollouts: RolloutEntry[];
  rollouts_note: string | null;
  edit_enabled: boolean;
  edit_disabled_reason: string | null;
  files: Record<string, string>;
  viewer: ViewerBlock | null;
  source: SourceBlock;
  /** null (or absent, in a bundle written before the toggle) unless the bundle holds both worlds of an edit. */
  worlds?: WorldsBlock | null;
}

// --- program.json (scene_program.json v1, the part the viewer reads) ------------------------------------

export interface RawPose {
  pos: Vec3;
  quat: QuatWxyz;
}

/** The named fields of a program object, without the pose (no index signature, so `Omit` and `extends` keep them). */
export interface ProgramObjectFields {
  id: number;
  name: string;
  cls: string;
  mobility: string;
  shape: { type: string; size?: Vec3; [key: string]: unknown };
}

export interface RawProgramObject extends ProgramObjectFields {
  pose: RawPose;
  [key: string]: unknown;
}

/** The named fields of a program robot, without the pose (`RobotSpec`: radius 0.3 and camera_height 0.6 m). */
export interface RobotFields {
  name: string;
  model: string;
  radius?: number;
  camera_height?: number;
}

export interface RawRobot extends RobotFields {
  pose: RawPose;
  [key: string]: unknown;
}

export interface RawWall {
  p0: [number, number];
  p1: [number, number];
  height: number;
  thickness: number;
}

export interface RawRoom {
  floor_polygon: [number, number][];
  walls: RawWall[];
  [key: string]: unknown;
}

export interface RawProgram {
  version: number;
  objects: RawProgramObject[];
  robots: RawRobot[];
  room: RawRoom;
  [key: string]: unknown;
}

// --- tracks/<rollout>.json (world2.viewer-track/1, src/world2/viewer/tracks.py) -------------------------

/** An OpenCV camera as in cameras.json: R world→camera, t, intrinsics in pixels. */
export interface OpenCvCamera {
  name: string;
  R: number[][];
  t: number[];
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  w: number;
  h: number;
}

export interface RawTrack {
  schema: "world2.viewer-track/1";
  t: number[];
  object_ids: number[];
  obj_pose: number[][][]; // (T, n_obj, 7): x y z w x y z
  robot_base: number[][]; // (T, 7)
  action: number[][];
  blocked: boolean[];
  cameras: OpenCvCamera[];
  events: unknown[];
  meta: Record<string, unknown>;
}

// --- loaded (three.js order) -----------------------------------------------------------------------

export interface Pose {
  pos: Vec3;
  xyzw: QuatXyzw;
}

/** A program object as loaded: its named fields, with the pose reordered (the loader keeps any other field). */
export interface ProgramObject extends ProgramObjectFields {
  pose: Pose;
}

export interface Robot extends RobotFields {
  pose: Pose;
}

export interface Program {
  version: number;
  objects: ProgramObject[];
  robots: Robot[];
  room: RawRoom;
}

export interface LoadedBundle {
  /** The URL the bundle's relative paths resolve against (ends in "/"). */
  base: string;
  bundle: BundleJson;
  program: Program;
  /** Plain-text notices for the page (inserted as text, never as markup). */
  notes: string[];
}

export interface Track {
  name: string;
  t: number[];
  objectIds: number[];
  objPose: Pose[][];
  robotBase: Pose[];
  action: number[][];
  blocked: boolean[];
  cameras: OpenCvCamera[];
  events: unknown[];
  meta: Record<string, unknown>;
}
