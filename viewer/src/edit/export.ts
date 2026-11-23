// The export (S5-R6, S5-A6): the pending moves as a `world2.edits/1` file, validated against the schema generated
// from the Python `EditFile` model (ruling 14), written in the exact form `EditFile.save` writes
// (`json.dumps(model_dump(mode="json", by_alias=True), sort_keys=True, indent=2) + "\n"`), so a file saved here and
// the same file re-saved by Python are byte-equal (controller ruling 2). That form carries pydantic's defaults, so
// each move also writes `"by": null` and `"quat": null`; the move is still `to: {pos: [x, y], yaw_deg}` only.
import validate from "../generated/edits.validate.js";
import { exportName } from "./name";
import type { EditState } from "./state";

export const EDITS_SCHEMA = "world2.edits/1";

/** Keys whose numbers are Python floats (pydantic `list[float]` / `float`): an integral value is written `90.0`. */
export const EDIT_FLOAT_KEYS: ReadonlySet<string> = new Set(["pos", "yaw_deg", "quat"]);

export interface EditFileDoc {
  schema: string;
  scene: string;
  name: string;
  base_program_sha: string;
  ops: { op: "move"; id: number; by: null; to: { pos: [number, number]; yaw_deg: number; quat: null } }[];
}

export interface ExportResult {
  name: string;
  filename: string;
  text: string;
  doc: EditFileDoc;
}

/** Nothing to export: editing is off for this bundle, no move is pending, or the file fails the schema. */
export class ExportRefused extends Error {
  override name = "ExportRefused";
}

/** Python's `repr(float)`: shortest round-trip digits, `x.0` when integral, exponent form below 1e-4 or from 1e16. */
export function pyFloat(v: number): string {
  if (!Number.isFinite(v)) throw new ExportRefused(`not a finite number: ${v}`);
  if (v === 0) return "0.0"; // -0 too: the export never writes a negative zero
  const sign = v < 0 ? "-" : "";
  const [mant = "", expText = "0"] = Math.abs(v).toExponential().split("e");
  const exp = Number(expText);
  const digits = mant.replace(".", "");
  if (exp < -4 || exp >= 16) {
    const m = digits.length > 1 ? `${digits[0]}.${digits.slice(1)}` : digits;
    const e = Math.abs(exp).toString().padStart(2, "0");
    return `${sign}${m}e${exp < 0 ? "-" : "+"}${e}`;
  }
  if (exp < 0) return `${sign}0.${"0".repeat(-exp - 1)}${digits}`;
  if (digits.length <= exp + 1) return `${sign}${digits}${"0".repeat(exp + 1 - digits.length)}.0`;
  return `${sign}${digits.slice(0, exp + 1)}.${digits.slice(exp + 1)}`;
}

/** Python's json string form with ensure_ascii: everything outside space..~ is escaped. */
function pyString(s: string): string {
  let out = '"';
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    const ch = s[i] ?? "";
    if (ch === '"') out += '\\"';
    else if (ch === "\\") out += "\\\\";
    else if (ch === "\n") out += "\\n";
    else if (ch === "\r") out += "\\r";
    else if (ch === "\t") out += "\\t";
    else if (ch === "\b") out += "\\b";
    else if (ch === "\f") out += "\\f";
    else if (c < 0x20 || c > 0x7e) out += `\\u${c.toString(16).padStart(4, "0")}`;
    else out += ch;
  }
  return `${out}"`;
}

/**
 * `json.dumps(value, sort_keys=True, indent=2) + "\n"` for JSON data. Numbers under a key of `floatKeys` (and in
 * arrays under it) are floats; other integral numbers are ints. Non-finite numbers are refused.
 */
export function pyJson(value: unknown, floatKeys: ReadonlySet<string>): string {
  const write = (v: unknown, indent: string, asFloat: boolean): string => {
    if (v === null) return "null";
    if (typeof v === "boolean") return v ? "true" : "false";
    if (typeof v === "number") return asFloat || !Number.isInteger(v) ? pyFloat(v) : String(v === 0 ? 0 : v);
    if (typeof v === "string") return pyString(v);
    const inner = `${indent}  `;
    if (Array.isArray(v)) {
      if (v.length === 0) return "[]";
      return `[\n${v.map((x) => inner + write(x, inner, asFloat)).join(",\n")}\n${indent}]`;
    }
    if (typeof v === "object") {
      const keys = Object.keys(v as object).sort();
      if (keys.length === 0) return "{}";
      const rec = v as Record<string, unknown>;
      const items = keys.map((k) => `${inner}${pyString(k)}: ${write(rec[k], inner, floatKeys.has(k))}`);
      return `{\n${items.join(",\n")}\n${indent}}`;
    }
    throw new ExportRefused(`cannot write a ${typeof v} as JSON`);
  };
  return `${write(value, "", false)}\n`;
}

/** The schema errors of `doc` (empty when it is a valid `world2.edits/1` file). */
export function validateEdits(doc: unknown): string[] {
  if (validate(doc)) return [];
  return (validate.errors ?? []).map((e) => `${e.instancePath || "/"} ${e.keyword}: ${e.message ?? ""}`.trim());
}

/** The edit file for the pending moves of `state`, named for `now` in `timeZone`; refused when there is none. */
export function exportEdits(state: EditState, now: Date, timeZone: string): ExportResult {
  if (!state.editEnabled) throw new ExportRefused(state.editDisabledReason ?? "editing is disabled for this bundle");
  const blocked = state.exportBlockedReason();
  if (blocked !== null) throw new ExportRefused(blocked);
  const pending = state.pending;
  if (pending.length === 0) throw new ExportRefused("no pending move to export");
  const name = exportName(now, timeZone);
  const doc: EditFileDoc = {
    schema: EDITS_SCHEMA,
    scene: state.scene,
    name,
    base_program_sha: state.programSha,
    ops: pending.map((m) => ({ op: "move", id: m.id, by: null, to: { pos: m.pos, yaw_deg: m.yaw_deg, quat: null } })),
  };
  const errors = validateEdits(doc);
  if (errors.length > 0) throw new ExportRefused(`the edit file fails the schema: ${errors.join("; ")}`);
  return { name, filename: `${name}.json`, text: pyJson(doc, EDIT_FLOAT_KEYS), doc };
}
