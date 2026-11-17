// The object list's row notes (spec §5.4 "Look"): a row says when its object is not drawn at this detail level
// and why it cannot be moved. One table row per combination of drawn, movable and not_movable_reason.
import { describe, expect, it } from "vitest";
import type { ObjectEntry } from "../src/bundle/types";
import { NOT_DRAWN, rowNotes } from "../src/ui/objects";

type Row = Pick<ObjectEntry, "drawn" | "movable" | "not_movable_reason">;

const TABLE: [Row, string[]][] = [
  [{ drawn: true, movable: true, not_movable_reason: null }, []],
  [{ drawn: false, movable: true, not_movable_reason: null }, [NOT_DRAWN]],
  [{ drawn: true, movable: false, not_movable_reason: "articulated" }, ["not movable: articulated"]],
  [{ drawn: true, movable: false, not_movable_reason: "no_gaussians" }, ["not movable: no Gaussians"]],
  [{ drawn: true, movable: false, not_movable_reason: null }, ["not movable"]],
  [{ drawn: false, movable: false, not_movable_reason: "articulated" }, [NOT_DRAWN, "not movable: articulated"]],
  [{ drawn: false, movable: false, not_movable_reason: "no_gaussians" }, [NOT_DRAWN, "not movable: no Gaussians"]],
  [{ drawn: false, movable: false, not_movable_reason: null }, [NOT_DRAWN, "not movable"]],
];

describe("rowNotes", () => {
  it("says 'not drawn at this detail level' in those words", () => {
    expect(NOT_DRAWN).toBe("not drawn at this detail level");
  });

  it.each(TABLE)("%o → %o", (row, want) => {
    expect(rowNotes(row)).toEqual(want);
  });
});
