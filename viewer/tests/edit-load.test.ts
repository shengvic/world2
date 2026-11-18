// S5 Task 10, ruling 6: loading a `world2.edits/1` file into a proxy-world bundle. The file is parsed, validated
// against the generated schema and bound to the bundle's scene and program hash; its moves (absolute `to` and
// relative `by`) become a preview of pending moves, and every operation the viewer cannot show is listed as "not
// previewed here". While such a file is loaded, Export is refused until the preview is cleared.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import fixture from "../../tests/fixtures/viewer_conventions.json";
import { poseFromWxyz } from "../src/bundle/load";
import type { ObjectEntry, Pose } from "../src/bundle/types";
import { ExportRefused, exportEdits } from "../src/edit/export";
import { EditFileRefused, NOT_PREVIEWED_HINT, previewEditFile } from "../src/edit/load";
import { EditState, type EditStorage } from "../src/edit/state";

const SITE = fileURLToPath(new URL("../../tests/fixtures/viewer_edit_site.json", import.meta.url));
const NOW = new Date("2026-11-17T09:05:00Z");
const SHA = fixture.program_sha;
const OTHER = "a".repeat(64);
const SIMROOM = fixture.objects.filter((o) => o.id < 100);
const MOBILITY: Record<number, string> = { 2: "dynamic", 6: "dynamic", 7: "dynamic", 20: "articulated" };

function entry(id: number, name: string, extra: Partial<ObjectEntry> = {}): ObjectEntry {
  return {
    id,
    name,
    cls: name,
    cls_source: "program",
    cls_confidence: null,
    mobility: MOBILITY[id] ?? "static",
    source_count: 1000,
    count: 1000,
    drawn: true,
    movable: true,
    not_movable_reason: null,
    ...extra,
  };
}

function memoryStorage(): EditStorage & { data: Map<string, string> } {
  const data = new Map<string, string>();
  return { data, getItem: (k) => data.get(k) ?? null, setItem: (k, v) => void data.set(k, v) };
}

function makeState(opts: { enabled?: boolean; storage?: EditStorage } = {}): EditState {
  const poses = new Map<number, Pose>(SIMROOM.map((o) => [o.id, poseFromWxyz(o.pos, o.quat)]));
  poses.set(20, poseFromWxyz([2, -2, 0.5], [1, 0, 0, 0]));
  return new EditState({
    scene: "simroom",
    programSha: SHA,
    editEnabled: opts.enabled ?? true,
    editDisabledReason: opts.enabled === false ? "this bundle shows an edited world" : null,
    objects: [...SIMROOM.map((o) => entry(o.id, o.name)), entry(20, "door", { not_movable_reason: "articulated" })],
    poses,
    storage: () => opts.storage ?? null,
  });
}

function file(ops: unknown[], over: Record<string, unknown> = {}): string {
  return JSON.stringify({
    schema: "world2.edits/1",
    scene: "simroom",
    name: "probe",
    base_program_sha: SHA,
    ops,
    ...over,
  });
}

const move = (id: number, spec: Record<string, unknown>) => ({ op: "move", id, to: null, by: null, ...spec });
/** The schema wants at least one operation. */
const ONE = [move(7, { by: { dpos: [0.1, 0] } })];

describe("refusals", () => {
  it("refuses text that is not JSON", () => {
    expect(() => previewEditFile("{not json", makeState())).toThrow(EditFileRefused);
    expect(() => previewEditFile("{not json", makeState())).toThrow(/not JSON/);
  });

  it("refuses a file that fails the world2.edits/1 schema, naming the error", () => {
    expect(() => previewEditFile(file([], { extra: 1 }), makeState())).toThrow(/schema.*additionalProperties/);
    expect(() => previewEditFile(file([{ op: "spin", id: 7 }]), makeState())).toThrow(/schema/);
  });

  it("refuses a file made for another program, showing both hashes", () => {
    const e = (() => {
      try {
        previewEditFile(file(ONE, { base_program_sha: OTHER }), makeState());
      } catch (err) {
        return err as Error;
      }
      throw new Error("not refused");
    })();
    expect(e).toBeInstanceOf(EditFileRefused);
    expect(e.message).toContain(OTHER);
    expect(e.message).toContain(SHA);
  });

  it("refuses a file made for another scene", () => {
    expect(() => previewEditFile(file(ONE, { scene: "garden" }), makeState())).toThrow(/garden.*simroom/);
  });

  it("refuses any file when editing is disabled for the bundle", () => {
    expect(() => previewEditFile(file(ONE), makeState({ enabled: false }))).toThrow(/edited world/);
  });
});

describe("what a loaded file previews", () => {
  it("the fixture edit: the relative move of the box is previewed, the removal of the bin is not", () => {
    const text = readFileSync(SITE, "utf-8");
    const p = previewEditFile(text, makeState());
    expect(p.name).toBe("viewer-site");
    expect(p.moves).toEqual([{ id: 7, pos: [0.1, 0.9], yaw_deg: 0 }]); // (-0.5, 1.5) + (0.6, -0.6)
    expect(p.unpreviewed).toHaveLength(1);
    expect(p.unpreviewed[0]).toMatch(/^op 0: remove bin \(6\)/);
  });

  it("an absolute move: pos [x, y] with yaw_deg, a yaw-only quat, and no rotation (keeps the old yaw)", () => {
    const p = previewEditFile(
      file([
        move(7, { to: { pos: [0.3, 1.2], yaw_deg: 37.5 } }),
        move(6, { to: { pos: [1, -1.5, 0.2], quat: [Math.cos(0.25), 0, 0, Math.sin(0.25)] } }),
        move(2, { to: { pos: [1.5, 0.8] } }),
      ]),
      makeState(),
    );
    expect(p.unpreviewed).toEqual([]);
    const byId = new Map(p.moves.map((m) => [m.id, m]));
    expect(byId.get(7)).toEqual({ id: 7, pos: [0.3, 1.2], yaw_deg: 37.5 });
    expect(byId.get(6)).toEqual({ id: 6, pos: [1, -1.5], yaw_deg: 28.6479 }); // 0.5 rad
    expect(byId.get(2)?.yaw_deg).toBeCloseTo(17.1887, 4); // the chair's program yaw (0.3 rad)
  });

  it("a relative move adds dpos to x, y and dyaw_deg to the yaw; moves of one object compose in order", () => {
    const p = previewEditFile(
      file([move(2, { by: { dpos: [0.1, -0.2], dyaw_deg: 10 } }), move(2, { by: { dpos: [0.1, 0, 0] } })]),
      makeState(),
    );
    expect(p.moves).toHaveLength(1);
    expect(p.moves[0]?.pos).toEqual([2.1, 0.8]);
    expect(p.moves[0]?.yaw_deg).toBeCloseTo(27.1887, 4);
  });

  it("lists every operation it cannot show, each with the reason", () => {
    const p = previewEditFile(
      file([
        { op: "remove", id: 6 },
        { op: "duplicate", id: 7, by: { dpos: [0.5, 0] } },
        move(7, { to: { pos: [0, 0, 0.6] } }), // changes z
        move(2, { to: { pos: [1, 1], quat: [0.9, 0.3, 0, 0.3] } }), // tilts
        move(2, { by: { dpos: [0, 0, 0.1] } }), // changes z
        move(20, { to: { pos: [1, 1] } }), // articulated
        move(7, { to: { pos: [0, 0] }, by: { dpos: [1, 0] } }), // both to and by
        move(5, { by: { dpos: [1] } }), // dpos of one number
      ]),
      makeState(),
    );
    expect(p.moves).toEqual([]);
    expect(p.unpreviewed).toHaveLength(8);
    expect(p.unpreviewed[0]).toMatch(/^op 0: remove bin \(6\)/);
    expect(p.unpreviewed[1]).toMatch(/^op 1: duplicate box \(7\)/);
    expect(p.unpreviewed[2]).toMatch(/^op 2: move box \(7\).*height/);
    expect(p.unpreviewed[3]).toMatch(/^op 3: move chair \(2\).*yaw/);
    expect(p.unpreviewed[4]).toMatch(/^op 4: move chair \(2\).*height/);
    expect(p.unpreviewed[5]).toMatch(/^op 5: move door \(20\).*articulated/);
    expect(p.unpreviewed[6]).toMatch(/^op 6: move box \(7\).*exactly one of to and by/);
    expect(p.unpreviewed[7]).toMatch(/^op 7: move sofa \(5\).*dpos/);
    expect(NOT_PREVIEWED_HINT).toMatch(/world2 edit/);
    expect(NOT_PREVIEWED_HINT).toMatch(/--edit/);
  });

  it("does not preview a move that follows an operation it cannot show on the same object", () => {
    const p = previewEditFile(file([{ op: "remove", id: 7 }, move(7, { by: { dpos: [0.1, 0] } })]), makeState());
    expect(p.moves).toEqual([]);
    expect(p.unpreviewed).toHaveLength(2);
  });

  it("lists an earlier shown move of an object a later operation it cannot show touches (deferred 233)", () => {
    const ops = [move(7, { to: { pos: [0.3, 1.2], yaw_deg: 10 } }), move(2, { by: { dpos: [0.1, 0] } })];
    const p = previewEditFile(file([...ops, { op: "remove", id: 7 }]), makeState());
    expect(p.moves.map((m) => m.id)).toEqual([2]);
    expect(p.unpreviewed).toHaveLength(2);
    expect(p.unpreviewed[0]).toMatch(/^op 0: move box \(7\) — a later operation on this object is not previewed here/);
    expect(p.unpreviewed[1]).toMatch(/^op 2: remove box \(7\)/);
  });

  it("a set holds back the moves of its object, before or after it (it may change mobility; final review I3)", () => {
    const set = { op: "set", id: 7, name: "crate", mobility: "static" };
    const SET_WHY = "changing an object's name, class, mobility, mass or colour is not previewed here";
    const other = move(2, { by: { dpos: [0.1, 0] } });
    const before = previewEditFile(file([set, move(7, { by: { dpos: [0.1, 0] } }), other]), makeState());
    expect(before.moves.map((m) => m.id)).toEqual([2]);
    expect(before.unpreviewed).toEqual([
      `op 0: set box (7) — ${SET_WHY}`,
      "op 1: move box (7) — it follows an operation on this object that is not previewed here",
    ]);
    const after = previewEditFile(file([move(7, { by: { dpos: [0.1, 0] } }), set, other]), makeState());
    expect(after.moves.map((m) => m.id)).toEqual([2]);
    expect(after.moves[0]).toEqual(before.moves[0]);
    expect(after.unpreviewed).toEqual([
      "op 0: move box (7) — a later operation on this object is not previewed here",
      `op 1: set box (7) — ${SET_WHY}`,
    ]);
  });
});

describe("the preview in the edit state", () => {
  it("shows the loaded moves without touching the draft, and clearing restores the draft", () => {
    const storage = memoryStorage();
    const state = makeState({ storage });
    state.move(2, 1.5, 1.0, 0);
    const draft = [...storage.data.values()];
    const p = previewEditFile(file([move(7, { to: { pos: [0.3, 1.2], yaw_deg: 37.5 } })]), state);
    state.loadPreview(p.name, p.moves, p.unpreviewed);
    expect(state.loaded?.name).toBe("probe");
    expect(state.pending.map((m) => m.id)).toEqual([7]);
    expect(state.previewPose(7)?.pos).toEqual([0.3, 1.2, 0.2]);
    expect(state.exportBlockedReason()).toBeNull(); // every operation is previewed
    expect(exportEdits(state, NOW, "UTC").doc.ops.map((o) => o.id)).toEqual([7]);
    state.move(7, 0.4, 1.2, 0); // a move on top of a loaded file stays out of the draft
    expect([...storage.data.values()]).toEqual(draft);
    state.clearPreview();
    expect(state.loaded).toBeNull();
    expect(state.pending.map((m) => m.id)).toEqual([2]);
  });

  it("blocks Export while the loaded file has operations it does not preview, until the preview is cleared", () => {
    const state = makeState();
    const p = previewEditFile(readFileSync(SITE, "utf-8"), state);
    state.loadPreview(p.name, p.moves, p.unpreviewed);
    expect(state.pending.map((m) => m.id)).toEqual([7]);
    expect(state.exportBlockedReason()).toMatch(/1 operation.*not previewed.*clear/);
    expect(() => exportEdits(state, NOW, "UTC")).toThrow(ExportRefused);
    expect(() => exportEdits(state, NOW, "UTC")).toThrow(/not previewed/);
    state.clearPreview();
    expect(state.exportBlockedReason()).toBeNull();
    expect(state.pending).toEqual([]);
  });

  it("blocks Export while a loaded set is not previewed (the page's export writes moves only)", () => {
    const state = makeState();
    const p = previewEditFile(
      file([{ op: "set", id: 7, color: [0.1, 0.2, 0.3] }, move(2, { by: { dpos: [0.1, 0] } })]),
      state,
    );
    state.loadPreview(p.name, p.moves, p.unpreviewed);
    expect(state.pending.map((m) => m.id)).toEqual([2]);
    expect(state.exportBlockedReason()).toMatch(/1 operation.*not previewed.*clear/);
    expect(() => exportEdits(state, NOW, "UTC")).toThrow(ExportRefused);
  });
});
