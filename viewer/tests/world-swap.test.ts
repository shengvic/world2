// The world swap (S5 final review B-I1, B-I2): the new world's pieces load together, hidden, before any old piece
// goes; a failed piece leaves the old world drawn and usable and is named by file; the order of the loaded pieces
// is the order the sequential code kept; removed overlays are freed.
import type { Group, Scene } from "three";
import { describe, expect, it } from "vitest";
import type { LoadedBundle, PieceEntry, Pose, Track } from "../src/bundle/types";
import { SparkBackend } from "../src/render/spark";
import { World } from "../src/scene/world";
import { fakePieces } from "./fake-pieces";

const BASE = "http://127.0.0.1:4173/";
const at = (x: number): Pose => ({ pos: [x, 0, 0.5], xyzw: [0, 0, 0, 1] });

function bundle(pieces: [number, string][], objects: number[]): LoadedBundle {
  const entries: PieceEntry[] = pieces.map(([id, file]) => ({ id, file, count: 1 }));
  const program = {
    version: 1,
    objects: objects.map((id) => ({ id, pose: at(id), shape: { size: [1, 1, 1] } })),
    robots: [{ pose: at(0), radius: 0.3, camera_height: 0.6 }],
    room: {
      floor_polygon: [
        [0, 0],
        [4, 0],
        [4, 4],
        [0, 4],
      ],
      walls: [],
    },
  };
  return { base: BASE, bundle: { pieces: entries }, program, notes: [] } as unknown as LoadedBundle;
}

const COUNTS: Record<string, number> = {
  [`${BASE}bg.ply`]: 100,
  [`${BASE}obj_1.ply`]: 10,
  [`${BASE}obj_2.ply`]: 20,
  [`${BASE}after/obj_2.ply`]: 21,
  [`${BASE}after/obj_3.ply`]: 30,
};

function track(): Track {
  return {
    name: "r0",
    t: [0, 1],
    objectIds: [1],
    objPose: [[at(1)], [at(2)]],
    robotBase: [at(0), at(1)],
    action: [
      [0, 0],
      [0, 0],
    ],
    blocked: [false, false],
    cameras: [],
  } as unknown as Track;
}

/** Let every queued promise callback run (the fake loads finish only when the test resolves them). */
async function settle(): Promise<void> {
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
}

async function loadedWorld() {
  const fake = fakePieces(COUNTS);
  const world = new World({
    width: 320,
    height: 240,
    backend: (scene: Scene, root: Group) =>
      new SparkBackend({ renderer: { render: () => undefined }, scene, root, pieces: fake.factory }),
  });
  const before = bundle(
    [
      [-1, "bg.ply"],
      [1, "obj_1.ply"],
      [2, "obj_2.ply"],
    ],
    [1, 2],
  );
  const p = world.load(before);
  await settle();
  for (const d of fake.pending.values()) d.resolve();
  await p;
  return { world, fake };
}

const AFTER = bundle(
  [
    [-1, "bg.ply"],
    [2, "after/obj_2.ply"],
    [3, "after/obj_3.ply"],
  ],
  [2, 3],
);

describe("World.load and World.swap", () => {
  it("starts every piece's load before any of them finishes (concurrent, B-I2)", async () => {
    const fake = fakePieces(COUNTS);
    const world = new World({
      width: 320,
      height: 240,
      backend: (scene: Scene, root: Group) =>
        new SparkBackend({ renderer: { render: () => undefined }, scene, root, pieces: fake.factory }),
    });
    const p = world.load(
      bundle(
        [
          [-1, "bg.ply"],
          [1, "obj_1.ply"],
          [2, "obj_2.ply"],
        ],
        [1, 2],
      ),
    );
    await settle();
    expect(fake.started).toEqual([`${BASE}bg.ply`, `${BASE}obj_1.ply`, `${BASE}obj_2.ply`]);
    // the last piece finishes first; each is placed as it resolves
    fake.pending.get(`${BASE}obj_2.ply`)?.resolve();
    await settle();
    fake.pending.get(`${BASE}obj_1.ply`)?.resolve();
    fake.pending.get(`${BASE}bg.ply`)?.resolve();
    await p;
    expect(world.loadedPieces()).toEqual([
      [-1, "bg.ply"],
      [1, "obj_1.ply"],
      [2, "obj_2.ply"],
    ]);
    expect(world.backend.gaussianCount()).toBe(130);
    expect(world.pieceLoads).toBe(3);
  });

  it("loads the new pieces hidden, then shows them and drops the old ones at once", async () => {
    const { world, fake } = await loadedWorld();
    const oldObjects = [...fake.objects];
    const p = world.swap(AFTER);
    await settle();
    expect(fake.started.slice(3)).toEqual([`${BASE}after/obj_2.ply`, `${BASE}after/obj_3.ply`]);
    const staged = fake.objects.slice(3);
    for (const o of staged) expect(o.visible).toBe(false);
    for (const o of oldObjects) expect(o.parent).not.toBeNull(); // nothing old is gone while the new world loads
    expect(world.backend.gaussianCount()).toBe(130);
    for (const d of [...fake.pending.values()].slice(3)) d.resolve();
    await p;
    for (const o of staged) expect(o.visible).toBe(true);
    expect(oldObjects[0]?.parent).not.toBeNull(); // the background is kept (same file)
    expect(oldObjects[1]?.parent).toBeNull();
    expect(oldObjects[2]?.parent).toBeNull();
    // the order the sequential code kept: kept ids first, then the loaded ones in the new world's order
    expect(world.loadedPieces()).toEqual([
      [-1, "bg.ply"],
      [2, "after/obj_2.ply"],
      [3, "after/obj_3.ply"],
    ]);
    expect(world.backend.gaussianCount()).toBe(151);
    expect([...world.boxes.keys()]).toEqual([2, 3]);
    expect(world.pieceLoads).toBe(5);
  });

  it("keeps the old world drawn and usable when a piece fails, and names every failed file (B-I1)", async () => {
    const { world, fake } = await loadedWorld();
    world.select(2);
    world.setTrack(track());
    const oldObjects = [...fake.objects];
    const oldBoxes = [...world.boxes.values()];
    const p = world.swap(AFTER);
    await settle();
    fake.pending.get(`${BASE}after/obj_2.ply`)?.reject(new Error("bad ply"));
    fake.pending.get(`${BASE}after/obj_3.ply`)?.reject(new Error("404"));
    await expect(p).rejects.toThrow(/after\/obj_2\.ply.*after\/obj_3\.ply/);
    for (const o of oldObjects) {
      expect(o.parent).not.toBeNull();
      expect(o.visible).toBe(true);
    }
    for (const o of fake.objects.slice(3)) expect(o.parent).toBeNull();
    expect(world.backend.gaussianCount()).toBe(130);
    expect([...world.boxes.values()]).toEqual(oldBoxes);
    expect(world.selected).toBe(2);
    expect(world.track?.name).toBe("r0");
    world.applyTime(1); // the old world still replays
    expect(world.frame).toBe(1);
    expect(world.loadedPieces()).toEqual([
      [-1, "bg.ply"],
      [1, "obj_1.ply"],
      [2, "obj_2.ply"],
    ]);
  });

  it("removes every piece it loaded when one of them fails, even one that finished", async () => {
    const { world, fake } = await loadedWorld();
    const p = world.swap(AFTER);
    await settle();
    fake.pending.get(`${BASE}after/obj_3.ply`)?.resolve();
    await settle();
    fake.pending.get(`${BASE}after/obj_2.ply`)?.reject(new Error("bad ply"));
    await expect(p).rejects.toThrow(/after\/obj_2\.ply/);
    await expect(p).rejects.not.toThrow(/obj_3/);
    for (const o of fake.objects.slice(3)) expect(o.parent).toBeNull();
    expect(world.backend.gaussianCount()).toBe(130);
    // and the next swap can load the same pieces again
    const q = world.swap(AFTER);
    await settle();
    for (const d of [...fake.pending.values()].slice(-2)) d.resolve();
    await q;
    expect(world.backend.gaussianCount()).toBe(151);
  });

  it("frees the geometry and materials of the overlays a swap replaces (B-M4)", async () => {
    const { world, fake } = await loadedWorld();
    const freed: string[] = [];
    const watch = (name: string, o: { addEventListener: (t: "dispose", f: () => void) => void }): void =>
      o.addEventListener("dispose", () => void freed.push(name));
    for (const box of world.boxes.values()) {
      watch(`box ${box.id} geometry`, box.lines.geometry);
      watch(`box ${box.id} material`, box.lines.material);
    }
    world.robotMarker.traverse((o) => {
      const line = o as unknown as { geometry?: typeof world.handle.geometry; material?: typeof world.handle.material };
      if (line.geometry !== undefined) watch("robot geometry", line.geometry);
      if (line.material !== undefined) watch("robot material", line.material);
    });
    const p = world.swap(AFTER);
    await settle();
    for (const d of [...fake.pending.values()].slice(3)) d.resolve();
    await p;
    expect(freed.sort()).toEqual(
      [
        "box 1 geometry",
        "box 1 material",
        "box 2 geometry",
        "box 2 material",
        "robot geometry",
        "robot material",
      ].sort(),
    );
  });
});

describe("World.applyTime in the robot camera (B-M3)", () => {
  it("draws the poses of the frame the recorded camera shows, and interpolated poses in a free camera", async () => {
    const { world } = await loadedWorld();
    world.setTrack(track());
    world.applyTime(0.5);
    expect(world.shownPose(1)?.pos[0]).toBeCloseTo(1.5, 12); // orbit: between frames
    world.setMode("robot");
    expect(world.shownPose(1)?.pos[0]).toBe(1); // robot: snapped to frame 0, as its camera is
    expect(world.boxes.get(1)?.poseNode.matrix.elements[12]).toBe(1); // the drawn box, too
    world.applyTime(0.75);
    expect(world.shownPose(1)?.pos[0]).toBe(1);
    world.applyTime(1);
    expect(world.shownPose(1)?.pos[0]).toBe(2);
    world.applyTime(0.5);
    world.setMode("orbit");
    expect(world.shownPose(1)?.pos[0]).toBeCloseTo(1.5, 12);
  });
});
