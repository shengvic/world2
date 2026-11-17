// The bundle loader: schema check, text errors, the rollouts note, and the one wxyz → xyzw reorder.
import { describe, expect, it } from "vitest";
import { BUNDLE_SCHEMA, BundleLoadError, type Fetcher, loadBundle, loadTrack, loadWorld } from "../src/bundle/load";
import type { QuatWxyz, RawProgram } from "../src/bundle/types";

const BASE = "http://127.0.0.1:8080/bundle/";
// an asymmetric unit quaternion, w x y z (the fixture's tilted pose)
const WXYZ: QuatWxyz = [0.8988771049900602, 0.24968808471946116, -0.2996257016633534, 0.19975046777556893];
const XYZW = [WXYZ[1], WXYZ[2], WXYZ[3], WXYZ[0]];

function program(): RawProgram {
  return {
    version: 1,
    name: "simroom",
    up: "z",
    units: "m",
    objects: [
      {
        id: 7,
        name: "box",
        cls: "box",
        mobility: "dynamic",
        pose: { pos: [0.5, -0.25, 0.2], quat: [...WXYZ] },
        shape: { type: "box", size: [0.4, 0.3, 0.4] },
      },
    ],
    robots: [
      { name: "robot", model: "builtin:diffdrive", radius: 0.3, pose: { pos: [1, 0.6, 0.15], quat: [...WXYZ] } },
    ],
    room: { floor_polygon: [], walls: [] },
  };
}

function bundle(over: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    schema: BUNDLE_SCHEMA,
    scene: "simroom",
    program: "program.json",
    program_sha: "0f19c3cd9b414909760c1cedda137db2326e21de3a2bc15fc1d265418e697172",
    labels: null,
    labels_status: "no_naming_stage",
    splat: { source_count: 24, count: 24, max_gaussians: null, sh_degree: 0, sh_degree_source: 0 },
    pieces: [{ id: 7, file: "pieces/obj_7.ply", count: 24 }],
    objects: [],
    rollouts: [
      {
        name: "r00000",
        file: "tracks/r00000.json",
        frames: 2,
        blocked_steps: 0,
        program_sha_recorded: "0f19c3cd9b414909760c1cedda137db2326e21de3a2bc15fc1d265418e697172",
        program_sha_form: "current",
        media: null,
        origin: "rollouts",
      },
    ],
    rollouts_note: null,
    edit_enabled: true,
    edit_disabled_reason: null,
    files: {},
    viewer: null,
    source: {
      proxy_manifest_sha: "a",
      rollouts_manifest_sha: "b",
      name_objects_manifest_sha: null,
      edit: null,
      commit: "c",
    },
    ...over,
  };
}

function track(): Record<string, unknown> {
  const p7 = [0.5, -0.25, 0.2, ...WXYZ];
  return {
    schema: "world2.viewer-track/1",
    t: [0, 0.125],
    object_ids: [7],
    obj_pose: [[[...p7]], [[...p7]]],
    robot_base: [[...p7], [...p7]],
    action: [
      [0, 1],
      [0, 1],
    ],
    blocked: [false, true],
    cameras: [],
    events: [],
    meta: {},
  };
}

function serve(files: Record<string, unknown>): Fetcher {
  return async (url: string) => {
    const rel = url.startsWith(BASE) ? url.slice(BASE.length) : url;
    if (!(rel in files)) return new Response("not found", { status: 404, statusText: "Not Found" });
    return new Response(JSON.stringify(files[rel]), { status: 200 });
  };
}

describe("loadBundle", () => {
  it("reorders each quaternion once, wxyz → xyzw, and leaves the raw data alone", async () => {
    const prog = program();
    const files = { "bundle.json": bundle(), "program.json": prog, "tracks/r00000.json": track() };
    const loaded = await loadBundle(BASE, serve(files));
    const obj = loaded.program.objects[0];
    expect(obj?.pose.xyzw).toEqual(XYZW);
    expect(obj?.pose.pos).toEqual([0.5, -0.25, 0.2]);
    expect(loaded.program.robots[0]?.pose.xyzw).toEqual(XYZW);
    // a second load of the same files gives the same order (no shared state, no in-place swap)
    expect((await loadBundle(BASE, serve(files))).program.objects[0]?.pose.xyzw).toEqual(XYZW);
    expect(prog.objects[0]?.pose.quat).toEqual(WXYZ);

    const entry = loaded.bundle.rollouts[0];
    if (entry === undefined) throw new Error("no rollout entry");
    const tr = await loadTrack(BASE, entry, serve(files));
    expect(tr.objPose[1]?.[0]?.xyzw).toEqual(XYZW);
    expect(tr.objPose[1]?.[0]?.pos).toEqual([0.5, -0.25, 0.2]);
    expect(tr.robotBase[0]?.xyzw).toEqual(XYZW);
    expect(tr.blocked).toEqual([false, true]);
  });

  it("refuses an unknown schema", async () => {
    const files = { "bundle.json": bundle({ schema: "world2.viewer-bundle/2" }), "program.json": program() };
    const err = await loadBundle(BASE, serve(files)).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(BundleLoadError);
    expect((err as Error).message).toMatch(/world2\.viewer-bundle\/2/);
    expect((err as Error).message).toMatch(/world2\.viewer-bundle\/1/);
  });

  it("gives a text error when bundle.json is missing", async () => {
    const err = await loadBundle(BASE, serve({ "program.json": program() })).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(BundleLoadError);
    const msg = (err as Error).message;
    expect(typeof msg).toBe("string");
    expect(msg).toMatch(/bundle\.json/);
    expect(msg).toMatch(/404/);
  });

  it("gives a text error when the fetch itself fails", async () => {
    const down: Fetcher = async () => {
      throw new TypeError("Failed to fetch");
    };
    const err = await loadBundle(BASE, down).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(BundleLoadError);
    expect((err as Error).message).toMatch(/bundle\.json/);
  });

  it("shows the rollouts note when there are no rollouts", async () => {
    const note = "no rollouts artifact for this scene";
    const files = { "bundle.json": bundle({ rollouts: [], rollouts_note: note }), "program.json": program() };
    const loaded = await loadBundle(BASE, serve(files));
    expect(loaded.bundle.rollouts).toEqual([]);
    expect(loaded.notes).toContain(note);
  });
});

describe("loadBundle refuses a malformed file by file and field (deferred 92, B-M2)", () => {
  async function refusal(files: Record<string, unknown>): Promise<string> {
    const err = await loadBundle(BASE, serve(files)).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(BundleLoadError);
    return (err as Error).message;
  }

  it("refuses a program object without a pose", async () => {
    const prog = program() as unknown as { objects: Record<string, unknown>[] };
    delete prog.objects[0]?.pose;
    const msg = await refusal({ "bundle.json": bundle(), "program.json": prog });
    expect(msg).toMatch(/program\.json/);
    expect(msg).toMatch(/objects\[0\]\.pose/);
  });

  it("refuses a program without a room, or a room without a floor polygon", async () => {
    const noRoom = { ...program(), room: undefined };
    expect(await refusal({ "bundle.json": bundle(), "program.json": noRoom })).toMatch(/program\.json.*room/);
    const noFloor = { ...program(), room: { walls: [] } };
    expect(await refusal({ "bundle.json": bundle(), "program.json": noFloor })).toMatch(
      /program\.json.*room\.floor_polygon/,
    );
  });

  it("refuses a robot without a pose", async () => {
    const prog = program() as unknown as { robots: Record<string, unknown>[] };
    delete prog.robots[0]?.pose;
    expect(await refusal({ "bundle.json": bundle(), "program.json": prog })).toMatch(
      /program\.json.*robots\[0\]\.pose/,
    );
  });

  it("refuses a bundle that holds two worlds and enables editing (B-M2)", async () => {
    const top = bundle({ edit_enabled: true, worlds: { before: {}, after: {} } });
    const msg = await refusal({ "bundle.json": top, "program.json": program() });
    expect(msg).toMatch(/bundle\.json/);
    expect(msg).toMatch(/worlds/);
    expect(msg).toMatch(/edit_enabled/);
  });
});

describe("loadTrack refuses a malformed track by file and field (deferred 92)", () => {
  async function refusal(over: Record<string, unknown>): Promise<string> {
    const files = { "bundle.json": bundle(), "program.json": program(), "tracks/r00000.json": { ...track(), ...over } };
    const loaded = await loadBundle(BASE, serve(files));
    const entry = loaded.bundle.rollouts[0];
    if (entry === undefined) throw new Error("no rollout entry");
    const err = await loadTrack(BASE, entry, serve(files)).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(BundleLoadError);
    return (err as Error).message;
  }

  it("names the file and the missing field", async () => {
    expect(await refusal({ robot_base: undefined })).toMatch(/tracks\/r00000\.json.*robot_base/);
    expect(await refusal({ obj_pose: undefined })).toMatch(/tracks\/r00000\.json.*obj_pose/);
    expect(await refusal({ t: "0" })).toMatch(/tracks\/r00000\.json.*\bt\b/);
  });

  it("refuses frame lists whose lengths differ from t", async () => {
    const p7 = [0.5, -0.25, 0.2, ...WXYZ];
    expect(await refusal({ robot_base: [[...p7]] })).toMatch(/tracks\/r00000\.json.*robot_base.*1.*2/);
    expect(await refusal({ obj_pose: [[[...p7]], []] })).toMatch(/tracks\/r00000\.json.*obj_pose\[1\]/);
  });
});

describe("loadWorld (a --with-before bundle, S5 Task 10)", () => {
  function worldBlock(b: Record<string, unknown>, over: Record<string, unknown> = {}): Record<string, unknown> {
    const keys = ["program", "program_sha", "labels", "labels_status", "splat", "pieces", "objects", "rollouts"];
    return { ...Object.fromEntries([...keys, "rollouts_note"].map((k) => [k, b[k]])), ...over };
  }

  it("puts the chosen world's fields in place of the top level's and loads its program", async () => {
    const top = bundle({ edit_enabled: false });
    const before = worldBlock(top, {
      program: "before/program.json",
      program_sha: "b".repeat(64),
      pieces: [{ id: 6, file: "before/pieces/obj_6.ply", count: 3 }],
    });
    const files = {
      "bundle.json": { ...top, worlds: { before, after: worldBlock(top) } },
      "program.json": program(),
      "before/program.json": { ...program(), objects: [] },
    };
    const loaded = await loadBundle(BASE, serve(files));
    const b = await loadWorld(loaded, "before", serve(files));
    expect(b.bundle.program_sha).toBe("b".repeat(64));
    expect(b.bundle.pieces).toEqual(before.pieces);
    expect(b.bundle.scene).toBe("simroom");
    expect(b.program.objects).toEqual([]);
    const a = await loadWorld(loaded, "after", serve(files));
    expect(a.bundle.program_sha).toBe(loaded.bundle.program_sha);
    expect(a.program.objects).toHaveLength(1);
  });

  it("refuses a bundle that holds one world", async () => {
    const files = { "bundle.json": bundle({ worlds: null }), "program.json": program() };
    const loaded = await loadBundle(BASE, serve(files));
    await expect(loadWorld(loaded, "before", serve(files))).rejects.toThrow(BundleLoadError);
  });
});
