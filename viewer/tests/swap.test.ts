// S5 Task 10, ruling 4: the before/after toggle swaps worlds in place. What to drop, load and keep is a pure plan
// over the pieces (a piece whose file is the same in both worlds stays loaded); the track after a toggle follows the
// drive clip at the same frame, clamped, or else falls back to the new world's first track at frame 0.
import { describe, expect, it } from "vitest";
import type { PieceEntry, RolloutEntry } from "../src/bundle/types";
import { nextTrack, planSwap } from "../src/scene/swap";

const piece = (id: number, file: string): PieceEntry => ({ id, file, count: 10 });

function rollout(name: string, origin: RolloutEntry["origin"], frames: number): RolloutEntry {
  return {
    name,
    file: `tracks/${name}.json`,
    frames,
    blocked_steps: 0,
    program_sha_recorded: "x",
    program_sha_form: "program_sha",
    media: null,
    origin,
  };
}

describe("planSwap", () => {
  it("keeps a piece whose id and file are unchanged, reloads one whose file differs, drops and adds the rest", () => {
    const current = new Map<number, string>([
      [-1, "pieces/bg.ply"],
      [6, "pieces/obj_6.ply"],
      [7, "pieces/obj_7.ply"],
    ]);
    const plan = planSwap(current, [
      piece(-1, "pieces/bg.ply"),
      piece(7, "before/pieces/obj_7.ply"),
      piece(9, "x.ply"),
    ]);
    expect(plan.keep).toEqual([-1]);
    expect(plan.drop).toEqual([6, 7]);
    expect(plan.load).toEqual([piece(7, "before/pieces/obj_7.ply"), piece(9, "x.ply")]);
  });

  it("from nothing loads everything, and to nothing drops everything", () => {
    expect(planSwap(new Map(), [piece(-1, "a"), piece(3, "b")])).toEqual({
      keep: [],
      drop: [],
      load: [piece(-1, "a"), piece(3, "b")],
    });
    expect(planSwap(new Map([[3, "b"]]), [])).toEqual({ keep: [], drop: [3], load: [] });
  });

  it("a toggle there and back restores the first set", () => {
    const after = [piece(-1, "pieces/bg.ply"), piece(7, "pieces/obj_7.ply")];
    const before = [
      piece(-1, "pieces/bg.ply"),
      piece(6, "before/pieces/obj_6.ply"),
      piece(7, "before/pieces/obj_7.ply"),
    ];
    const start = new Map(after.map((p) => [p.id, p.file]));
    const there = planSwap(start, before);
    const mid = new Map(start);
    for (const id of there.drop) mid.delete(id);
    for (const p of there.load) mid.set(p.id, p.file);
    expect(mid).toEqual(new Map(before.map((p) => [p.id, p.file])));
    const back = planSwap(mid, after);
    expect(back.keep).toEqual([-1]);
    expect(back.drop).toEqual([6, 7]);
    expect(back.load).toEqual([piece(7, "pieces/obj_7.ply")]);
  });
});

describe("nextTrack", () => {
  const before = [rollout("edit-s-drive-before", "edit-drive-before", 16), rollout("r00000", "rollouts", 40)];
  const after = [rollout("edit-s-drive-after", "edit-drive-after", 12)];

  it("follows a drive clip to the other world's drive clip at the same frame", () => {
    expect(nextTrack({ origin: "edit-drive-after", frame: 5 }, before)).toEqual({
      name: "edit-s-drive-before",
      frame: 5,
    });
    expect(nextTrack({ origin: "edit-drive-before", frame: 5 }, after)).toEqual({
      name: "edit-s-drive-after",
      frame: 5,
    });
  });

  it("clamps the frame to the other clip's length", () => {
    expect(nextTrack({ origin: "edit-drive-before", frame: 15 }, after)).toEqual({
      name: "edit-s-drive-after",
      frame: 11,
    });
  });

  it("gives way to the new world's first track at frame 0 for any other track, or none", () => {
    expect(nextTrack({ origin: "rollouts", frame: 30 }, after)).toEqual({ name: "edit-s-drive-after", frame: 0 });
    expect(nextTrack(null, before)).toEqual({ name: "edit-s-drive-before", frame: 0 });
    const noDrive = [rollout("r00000", "rollouts", 40)];
    expect(nextTrack({ origin: "edit-drive-after", frame: 5 }, noDrive)).toEqual({ name: "r00000", frame: 0 });
  });

  it("is null when the new world has no track", () => {
    expect(nextTrack({ origin: "edit-drive-after", frame: 5 }, [])).toBeNull();
  });
});
