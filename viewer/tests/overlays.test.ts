// Box overlays (S5-R3): one LineSegments per box, its 8 local corners in `box_corners` order, parented under the
// object's pose node. Through the pose they land on the golden fixture's corners_world. Labels are text only.
import { Vector3 } from "three";
import { describe, expect, it } from "vitest";
import fixture from "../../tests/fixtures/viewer_conventions.json";
import { poseFromWxyz } from "../src/bundle/load";
import type { Vec3 } from "../src/bundle/types";
import { type LabelDocument, labelText, makeBoxOverlay, makeLabel } from "../src/scene/overlays";

const TOL_M = 1e-6;

describe("box overlay geometry", () => {
  it("puts the 8 corners, through the pose node, on the fixture's corners_world, in order", () => {
    expect(fixture.objects.length).toBeGreaterThan(0);
    for (const o of fixture.objects) {
      const box = makeBoxOverlay(o.id, poseFromWxyz(o.pos, o.quat), o.size as Vec3);
      expect(box.lines.parent).toBe(box.poseNode);
      const pos = box.lines.geometry.getAttribute("position");
      expect(pos.count).toBe(8);
      box.poseNode.updateMatrixWorld(true);
      for (let i = 0; i < 8; i += 1) {
        const got = new Vector3().fromBufferAttribute(pos, i).applyMatrix4(box.lines.matrixWorld);
        const want = o.corners_world[i] as number[];
        expect(Math.abs(got.x - (want[0] as number))).toBeLessThan(TOL_M);
        expect(Math.abs(got.y - (want[1] as number))).toBeLessThan(TOL_M);
        expect(Math.abs(got.z - (want[2] as number))).toBeLessThan(TOL_M);
      }
    }
  });

  it("draws the 12 edges of the box", () => {
    const box = makeBoxOverlay(1, { pos: [0, 0, 0], xyzw: [0, 0, 0, 1] }, [1, 2, 3]);
    const index = box.lines.geometry.getIndex();
    expect(index?.count).toBe(24);
    const edges = new Set<string>();
    for (let i = 0; i < 24; i += 2) {
      const a = index?.getX(i) as number;
      const b = index?.getX(i + 1) as number;
      edges.add(`${Math.min(a, b)}-${Math.max(a, b)}`);
    }
    expect(edges.size).toBe(12);
  });
});

/** A stand-in document: elements keep their text; any attempt to write markup fails the test. */
function textOnlyDocument(): LabelDocument & { made: { textContent: string }[] } {
  const made: { textContent: string }[] = [];
  return {
    made,
    createElement: (() => {
      const el = {
        textContent: "",
        className: "",
        dataset: {} as Record<string, string>,
        set innerHTML(_v: string) {
          throw new Error("a label was written as HTML");
        },
      };
      made.push(el);
      return el;
    }) as unknown as LabelDocument["createElement"],
  };
}

describe("labels", () => {
  it("shows the name, with the naming confidence when there is one", () => {
    expect(labelText({ name: "chair", cls_confidence: null })).toBe("chair");
    expect(labelText({ name: "chair", cls_confidence: 0.873 })).toBe("chair 87 %");
  });

  it("builds the label as text, never as markup", () => {
    const hostile = '<img src=x onerror="alert(1)">';
    const doc = textOnlyDocument();
    const el = makeLabel(doc, 3, { name: hostile, cls_confidence: null });
    expect(el.textContent).toBe(hostile);
    expect(doc.made).toHaveLength(1);
    expect(el.dataset.objectId).toBe("3");
  });
});
