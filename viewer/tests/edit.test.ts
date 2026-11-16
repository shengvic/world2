// S5-A6 (function level): move SimRoom's object 7, export, and the file validates against the schema generated from
// the Python EditFile model, carries the fixture's program hash and equals the committed golden; the preview pose
// equals the preview golden that pytest checks against `apply_edits` (S5-A8 function level, ruling 23).
// UPDATE_GOLDEN=1 writes the two goldens; without it this test only compares.
//
// The object list is built here from `tests/fixtures/viewer_conventions.json` (controller ruling 3): that file has
// each object's id, name and pose but no bundle fields, so mobility follows SimRoom's program and the Gaussian counts
// are set > 0; synthetic entries cover the articulated, no-Gaussian and not-drawn cases (ruling 7).
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import fixture from "../../tests/fixtures/viewer_conventions.json";
import { poseFromWxyz } from "../src/bundle/load";
import type { ObjectEntry, Pose } from "../src/bundle/types";
import { EDIT_FLOAT_KEYS, ExportRefused, exportEdits, pyFloat, pyJson, validateEdits } from "../src/edit/export";
import { EditRefused, EditState, type EditStorage, PREVIEW_NOTICE, yawQuatWxyz } from "../src/edit/state";

const NOW = new Date("2026-11-16T09:05:00Z");
const ZONE = "UTC";
/** The golden move: object 7 (box, dynamic) to a free floor spot, with a yaw that is not a multiple of 90°. */
const GOLDEN = { id: 7, x: 0.3, y: 1.2, yaw: 37.5 };
const EXAMPLE = fileURLToPath(new URL("../../tests/fixtures/viewer_edit_example.json", import.meta.url));
const PREVIEW = fileURLToPath(new URL("../../tests/fixtures/viewer_edit_preview.json", import.meta.url));
const UPDATE = process.env.UPDATE_GOLDEN === "1";

/** SimRoom's mobility (src/world2/capture/synthetic.py: simroom_program). */
const MOBILITY: Record<number, string> = { 0: "static", 1: "static", 2: "dynamic", 3: "static" };
Object.assign(MOBILITY, { 4: "static", 5: "static", 6: "dynamic", 7: "dynamic" });

const SIMROOM = fixture.objects.filter((o) => o.id < 100); // id 100 is the fixture's tilted box, not a program object

function entry(id: number, name: string, extra: Partial<ObjectEntry> = {}): ObjectEntry {
  return {
    id,
    name,
    cls: name,
    cls_source: "program",
    cls_confidence: null,
    mobility: MOBILITY[id] ?? "dynamic",
    source_count: 1000,
    count: 1000,
    drawn: true,
    movable: true,
    not_movable_reason: null,
    ...extra,
  };
}

const SYNTHETIC: ObjectEntry[] = [
  entry(20, "door", { mobility: "articulated", movable: false, not_movable_reason: "articulated" }),
  entry(21, "ghost", { source_count: 0, count: 0, drawn: false, movable: false, not_movable_reason: "no_gaussians" }),
  entry(22, "capped", { count: 0, drawn: false }),
];

function poses(): Map<number, Pose> {
  const out = new Map<number, Pose>(SIMROOM.map((o) => [o.id, poseFromWxyz(o.pos, o.quat)]));
  for (const o of SYNTHETIC) out.set(o.id, poseFromWxyz([2, -2, 0.5], [1, 0, 0, 0]));
  return out;
}

function makeState(opts: { enabled?: boolean; storage?: () => EditStorage | null } = {}): EditState {
  return new EditState({
    scene: "simroom",
    programSha: fixture.program_sha,
    editEnabled: opts.enabled ?? true,
    editDisabledReason: opts.enabled === false ? "this bundle shows an edited world" : null,
    objects: [...SIMROOM.map((o) => entry(o.id, o.name)), ...SYNTHETIC],
    poses: poses(),
    storage: opts.storage ?? (() => null),
  });
}

function memoryStorage(): EditStorage & { data: Map<string, string> } {
  const data = new Map<string, string>();
  return {
    data,
    getItem: (k) => data.get(k) ?? null,
    setItem: (k, v) => {
      data.set(k, v);
    },
  };
}

function compareOrWrite(path: string, text: string): void {
  if (UPDATE) writeFileSync(path, text);
  expect(text).toBe(readFileSync(path, "utf-8"));
}

describe("the golden move (S5-A6, S5-A8 function level)", () => {
  const state = makeState();
  state.move(GOLDEN.id, GOLDEN.x, GOLDEN.y, GOLDEN.yaw);
  const out = exportEdits(state, NOW, ZONE);

  it("validates against the generated schema", () => {
    expect(validateEdits(JSON.parse(out.text))).toEqual([]);
  });

  it("is bound to the fixture's program hash, names the scene and has exactly the five keys", () => {
    const doc = JSON.parse(out.text) as Record<string, unknown>;
    expect(Object.keys(doc).sort()).toEqual(["base_program_sha", "name", "ops", "scene", "schema"]);
    expect(doc.base_program_sha).toBe(fixture.program_sha);
    expect(doc.scene).toBe("simroom");
    expect(doc.schema).toBe("world2.edits/1");
    expect(out.name).toBe("viewer-20261116-0905");
    expect(out.filename).toBe("viewer-20261116-0905.json");
  });

  it("equals the committed golden edit file", () => {
    compareOrWrite(EXAMPLE, out.text);
  });

  it("previews the pose the golden preview records", () => {
    const pose = state.previewPose(GOLDEN.id);
    if (pose === null) throw new Error("no preview pose");
    const [x, y, z, w] = pose.xyzw;
    const preview = {
      schema: "world2.viewer-edit-preview/1",
      objects: [{ id: GOLDEN.id, pos: pose.pos, quat: [w, x, y, z], yaw_deg: GOLDEN.yaw }],
    };
    expect(pose.pos[2]).toBe(0.2); // the old height (S3 keeps z for a 2-number pos)
    compareOrWrite(PREVIEW, `${JSON.stringify(preview, null, 2)}\n`);
  });
});

describe("pending moves", () => {
  it("rounds pos to 1e-5 m and yaw to 1e-4°", () => {
    const state = makeState();
    const m = state.move(7, 0.123456789, -1.000004, 12.345678);
    expect(m).toEqual({ id: 7, pos: [0.12346, -1], yaw_deg: 12.3457 });
    expect(Object.is(state.move(6, -0.000001, 0.5, -0.00001).pos[0], 0)).toBe(true); // never -0
  });

  it("keeps one move per object: a re-move replaces the first, and undo restores it", () => {
    const state = makeState();
    state.move(7, 0.3, 1.2, 10);
    state.move(2, 1.5, -1, 0);
    state.move(7, 0.4, 1.1, 20);
    expect(state.pending).toEqual([
      { id: 2, pos: [1.5, -1], yaw_deg: 0 },
      { id: 7, pos: [0.4, 1.1], yaw_deg: 20 },
    ]);
    expect(state.undo()).toBe(true);
    expect(state.pending).toEqual([
      { id: 2, pos: [1.5, -1], yaw_deg: 0 },
      { id: 7, pos: [0.3, 1.2], yaw_deg: 10 },
    ]);
    expect(state.undo()).toBe(true);
    expect(state.undo()).toBe(true);
    expect(state.pending).toEqual([]);
    expect(state.undo()).toBe(false);
    expect(state.previewPose(7)).toBeNull();
  });

  it("exports the ops in ascending object id", () => {
    const state = makeState();
    state.move(7, 0.3, 1.2, 37.5);
    state.move(2, 1.5, -1, 90);
    const doc = JSON.parse(exportEdits(state, NOW, ZONE).text) as { ops: { id: number }[] };
    expect(doc.ops.map((o) => o.id)).toEqual([2, 7]);
  });

  it("writes a pure yaw quaternion (w x y z) for the preview", () => {
    const [w, x, y, z] = yawQuatWxyz(90);
    expect([x, y]).toEqual([0, 0]);
    expect(w).toBeCloseTo(Math.SQRT1_2, 15);
    expect(z).toBeCloseTo(Math.SQRT1_2, 15);
  });

  it("shows the notice in those words", () => {
    expect(PREVIEW_NOTICE).toBe("Preview only — not simulated. Apply with `world2 edit`.");
  });
});

describe("the draft (localStorage)", () => {
  it("restores the pending moves in a new session", () => {
    const store = memoryStorage();
    const a = makeState({ storage: () => store });
    a.move(7, 0.3, 1.2, 37.5);
    const b = makeState({ storage: () => store });
    expect(b.pending).toEqual(a.pending);
  });

  it("survives a throwing localStorage", () => {
    const throwing: EditStorage = {
      getItem: () => {
        throw new Error("SecurityError");
      },
      setItem: () => {
        throw new Error("QuotaExceededError");
      },
    };
    for (const storage of [
      () => throwing,
      () => {
        throw new Error("localStorage is not available");
      },
    ]) {
      const state = makeState({ storage });
      state.move(7, 0.3, 1.2, 37.5);
      expect(state.pending).toEqual([{ id: 7, pos: [0.3, 1.2], yaw_deg: 37.5 }]);
      expect(state.undo()).toBe(true);
      expect(state.draftError).not.toBeNull();
    }
  });
});

describe("what can be moved (ruling 7)", () => {
  it("refuses an articulated object and one with no Gaussians, each with its reason", () => {
    const state = makeState();
    expect(state.movability(20)).toBe("not movable: articulated");
    expect(state.movability(21)).toBe("not movable: no Gaussians");
    expect(() => state.move(20, 0, 0, 0)).toThrow(new EditRefused("door: not movable: articulated"));
    expect(() => state.move(21, 0, 0, 0)).toThrow(new EditRefused("ghost: not movable: no Gaussians"));
    expect(state.pending).toEqual([]);
  });

  it("moves an object that is not drawn at this detail level but has Gaussians", () => {
    const state = makeState();
    expect(state.movability(22)).toBeNull();
    expect(state.move(22, 1, 1, 0)).toEqual({ id: 22, pos: [1, 1], yaw_deg: 0 });
  });

  it("refuses an unknown id and a non-finite value", () => {
    const state = makeState();
    expect(() => state.move(99, 0, 0, 0)).toThrow(EditRefused);
    expect(() => state.move(7, Number.NaN, 0, 0)).toThrow(EditRefused);
    expect(() => state.move(7, 0, 0, Number.POSITIVE_INFINITY)).toThrow(EditRefused);
  });

  it("exports nothing when editing is disabled, and nothing when no move is pending", () => {
    const off = makeState({ enabled: false });
    expect(() => off.move(7, 0.3, 1.2, 37.5)).toThrow(EditRefused);
    expect(() => exportEdits(off, NOW, ZONE)).toThrow(ExportRefused);
    expect(() => exportEdits(makeState(), NOW, ZONE)).toThrow(new ExportRefused("no pending move to export"));
  });
});

describe("the generated validator accepts and refuses what EditFile does", () => {
  const valid = {
    schema: "world2.edits/1",
    scene: "simroom",
    name: "viewer-20261116-0905",
    base_program_sha: fixture.program_sha,
    ops: [{ op: "move", id: 7, to: { pos: [0.3, 1.2], yaw_deg: 37.5 } }],
  };
  it("accepts a valid move", () => {
    expect(validateEdits(valid)).toEqual([]);
  });
  it.each([
    ["an unknown top-level key", { ...valid, extra: 1 }],
    ["an unknown key in an op", { ...valid, ops: [{ op: "move", id: 7, to: { pos: [0, 0] }, spin: 1 }] }],
    ["a bad name", { ...valid, name: "Viewer 1" }],
    ["a bad hash", { ...valid, base_program_sha: "abc" }],
    ["empty ops", { ...valid, ops: [] }],
    ["an unknown op", { ...valid, ops: [{ op: "rotate", id: 7 }] }],
    ["a wrong schema", { ...valid, schema: "world2.edits/2" }],
  ])("refuses %s", (_what, doc) => {
    expect(validateEdits(doc).length).toBeGreaterThan(0);
  });
});

describe("the writer matches Python's json.dumps(sort_keys=True, indent=2)", () => {
  it.each([
    [0.3, "0.3"],
    [90, "90.0"],
    [-1.5, "-1.5"],
    [0, "0.0"],
    [1e-5, "1e-05"],
    [1.5e-7, "1.5e-07"],
    [0.0001, "0.0001"],
    [1e16, "1e+16"],
    [1234567890123456, "1234567890123456.0"],
    [0.1 + 0.2, "0.30000000000000004"],
    [-123.456, "-123.456"],
  ])("formats the float %s as %s", (x, want) => {
    expect(pyFloat(x)).toBe(want);
  });

  it("sorts keys, indents by 2, writes ints as ints in non-float keys and escapes non-ASCII", () => {
    const text = pyJson({ b: [], a: { pos: [1, 0.5], id: 3, s: 'é"\n\u007f' }, c: {} }, EDIT_FLOAT_KEYS);
    expect(text).toBe(
      '{\n  "a": {\n    "id": 3,\n    "pos": [\n      1.0,\n      0.5\n    ],\n    "s": "\\u00e9\\"\\n\\u007f"\n  },\n' +
        '  "b": [],\n  "c": {}\n}\n',
    );
  });
});
