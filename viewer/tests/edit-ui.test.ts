// The edit panel's gestures and file input (S5-R6, Task 10), driven with stand-in elements (no DOM in Node):
// starting a turn on the yaw handle's tip does not turn the object (C-4), and a file that cannot be read gives a
// status line instead of an unhandled rejection (deferred 232).
import type { Group, Scene } from "three";
import { describe, expect, it } from "vitest";
import type { LoadedBundle, ObjectEntry, Pose } from "../src/bundle/types";
import { EditState } from "../src/edit/state";
import { type EditElements, EditPanel } from "../src/edit/ui";
import { SparkBackend } from "../src/render/spark";
import { World } from "../src/scene/world";
import { fakePieces } from "./fake-pieces";

const BASE = "http://127.0.0.1:4173/";
const POSE: Pose = { pos: [2, 2, 0.25], xyzw: [0, 0, 0, 1] };

type Listener = (e: { key?: string }) => void;

/** A stand-in element: the fields the panel reads and writes, and its listeners by event type. */
function element(): Record<string, unknown> & { fire: (type: string) => void } {
  const listeners = new Map<string, Listener[]>();
  const doc = { createElement: () => ({ dataset: {}, textContent: "" }) };
  return {
    textContent: "",
    hidden: true,
    disabled: false,
    value: "",
    title: "",
    dataset: {},
    files: null,
    ownerDocument: doc,
    get valueAsNumber(): number {
      return Number(this.value);
    },
    replaceChildren: () => undefined,
    addEventListener: (type: string, f: Listener) => void listeners.set(type, [...(listeners.get(type) ?? []), f]),
    fire: (type: string) => {
      for (const f of listeners.get(type) ?? []) f({});
    },
  };
}

function elements(): EditElements & Record<string, ReturnType<typeof element>> {
  const names = ["notice", "disabled", "target", "fields", "x", "y", "yaw", "move", "undo", "exportButton"];
  const all = [...names, "pending", "status", "file", "clear", "loaded"];
  return Object.fromEntries(all.map((n) => [n, element()])) as unknown as EditElements &
    Record<string, ReturnType<typeof element>>;
}

const entry: ObjectEntry = {
  id: 1,
  name: "box",
  cls: "box",
  cls_source: "program",
  cls_confidence: null,
  mobility: "dynamic",
  source_count: 10,
  count: 10,
  drawn: true,
  movable: true,
  not_movable_reason: null,
};

async function panel() {
  const fake = fakePieces({ [`${BASE}obj_1.ply`]: 10 });
  const world = new World({
    width: 640,
    height: 480,
    backend: (scene: Scene, root: Group) =>
      new SparkBackend({ renderer: { render: () => undefined }, scene, root, pieces: fake.factory }),
  });
  const floor = [
    [0, 0],
    [4, 0],
    [4, 4],
    [0, 4],
  ];
  const program = {
    version: 1,
    objects: [{ id: 1, pose: POSE, shape: { size: [0.5, 0.5, 0.5] } }],
    robots: [{ pose: POSE, radius: 0.3, camera_height: 0.6 }],
    room: { floor_polygon: floor, walls: [] },
  };
  const loaded = {
    base: BASE,
    bundle: { pieces: [{ id: 1, file: "obj_1.ply", count: 10 }] },
    program,
    notes: [],
  } as unknown as LoadedBundle;
  const p = world.load(loaded);
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
  for (const d of fake.pending.values()) d.resolve();
  await p;
  const state = new EditState({
    scene: "simroom",
    programSha: "a".repeat(64),
    editEnabled: true,
    editDisabledReason: null,
    objects: [entry],
    poses: new Map([[1, POSE]]),
    storage: () => null,
  });
  const el = elements();
  const ui = new EditPanel(el, state, world, new Map([[1, "box"]]), () => undefined);
  world.select(1);
  ui.selectionChanged();
  return { world, ui, el };
}

/** The yaw (degrees) of a z-rotation quaternion x y z w. */
const yawOf = (p: Pose): number => (2 * Math.atan2(p.xyzw[2], p.xyzw[3]) * 180) / Math.PI;

describe("the turn gesture (C-4)", () => {
  it("does not turn the object when the pointer has not left the handle's tip", async () => {
    const { world, ui } = await panel();
    const tip = world.handleTipPx();
    if (tip === null) throw new Error("the handle's tip is not in view");
    expect(ui.pointerDown(tip[0], tip[1])).toBe(true);
    ui.pointerMove(tip[0], tip[1]);
    const shown = world.shownPose(1);
    if (shown === null) throw new Error("no pose");
    expect(Math.abs(yawOf(shown))).toBeLessThan(1e-6);
    expect(shown.pos).toEqual(POSE.pos);
  });

  it("turns the object toward the pointer as it moves round", async () => {
    const { world, ui } = await panel();
    const tip = world.handleTipPx();
    if (tip === null) throw new Error("the handle's tip is not in view");
    ui.pointerDown(tip[0], tip[1]);
    ui.pointerMove(tip[0], tip[1] - 40);
    const shown = world.shownPose(1);
    expect(shown === null ? 0 : Math.abs(yawOf(shown))).toBeGreaterThan(1);
  });
});

describe("loading an edit file the browser cannot read (deferred 232)", () => {
  it("says so in the status line and clears the input", async () => {
    const { el } = await panel();
    const input = el.file as unknown as ReturnType<typeof element>;
    input.files = [{ name: "edits.json", text: () => Promise.reject(new Error("permission denied")) }];
    input.value = "edits.json";
    input.fire("change");
    for (let i = 0; i < 10; i += 1) await Promise.resolve();
    expect(el.status.textContent).toBe("could not read edits.json: permission denied");
    expect(el.status.dataset).toEqual({ kind: "error" });
    expect(el.file.value).toBe("");
  });
});
