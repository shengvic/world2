// Overlays (spec §5.4 "Look"): object boxes from the program, names with the naming confidence, and the walls and
// floor outline. Each box is one LineSegments whose geometry holds its 8 local corners in `box_corners` order,
// parented under a node carrying the object's pose, so a later pose (replay, edit) moves the node only.
// Names go into the page as text (textContent); nothing here writes markup.
import {
  Box3,
  BufferGeometry,
  Color,
  Float32BufferAttribute,
  Group,
  LineBasicMaterial,
  LineSegments,
  Matrix4,
  type Ray,
  Vector3,
} from "three";
import type { ObjectEntry, Pose, RawRoom, Vec3 } from "../bundle/types";
import { boxCornersLocal, poseMatrix } from "../math/conventions";

export const BOX_COLOUR = new Color(0x39d0ff);
export const SELECTED_COLOUR = new Color(0xffc23d);
export const ROOM_COLOUR = new Color(0x8f9bb3);

// the 12 edges of a box in `box_corners` order: the z = −1 face, the z = +1 face, then the 4 verticals
const BOX_EDGES = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7];

export interface BoxOverlay {
  id: number;
  size: Vec3;
  /** Carries the object's pose (inside the z-up world root). */
  poseNode: Group;
  /** The box edges, in the object's own frame. */
  lines: LineSegments<BufferGeometry, LineBasicMaterial>;
}

/** Place a pose node: its matrix is the pose, taken whole. */
export function setPose(node: Group, pose: Pose): void {
  node.matrixAutoUpdate = false;
  node.matrix.copy(poseMatrix(pose));
  node.matrixWorldNeedsUpdate = true;
}

export function makeBoxOverlay(id: number, pose: Pose, size: Vec3): BoxOverlay {
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(boxCornersLocal(size).flat(), 3));
  geometry.setIndex(BOX_EDGES);
  const lines = new LineSegments(geometry, new LineBasicMaterial({ color: BOX_COLOUR.clone() }));
  lines.name = `box ${id}`;
  const poseNode = new Group();
  poseNode.name = `object ${id}`;
  setPose(poseNode, pose);
  poseNode.add(lines);
  return { id, size, poseNode, lines };
}

export function setBoxSelected(box: BoxOverlay, selected: boolean): void {
  box.lines.material.color.copy(selected ? SELECTED_COLOUR : BOX_COLOUR);
}

/** The world point above a box's centre where its name is drawn (z-up world). */
export function labelAnchor(box: BoxOverlay): Vector3 {
  return new Vector3(0, 0, box.size[2] / 2).applyMatrix4(box.poseNode.matrix);
}

/**
 * The distance along a world-frame ray (in the z-up world) to a box, or null if the ray misses it. The ray is taken
 * into the box's frame, where the box is axis-aligned.
 */
export function rayHitsBox(box: BoxOverlay, ray: Ray): number | null {
  const toLocal = new Matrix4().copy(box.poseNode.matrix).invert();
  const local = ray.clone().applyMatrix4(toLocal);
  const half = new Vector3(...box.size).multiplyScalar(0.5);
  const hit = local.intersectBox(new Box3(half.clone().negate(), half), new Vector3());
  if (hit === null) return null;
  return hit.applyMatrix4(box.poseNode.matrix).distanceTo(ray.origin);
}

/** The floor polygon and each wall as a rectangle, as line segments in the z-up world. */
export function makeRoomOutline(room: RawRoom): LineSegments<BufferGeometry, LineBasicMaterial> {
  const pts: number[] = [];
  const seg = (a: Vec3, b: Vec3): void => {
    pts.push(...a, ...b);
  };
  const poly = room.floor_polygon;
  poly.forEach((p, i) => {
    const q = poly[(i + 1) % poly.length] as [number, number];
    seg([p[0], p[1], 0], [q[0], q[1], 0]);
  });
  for (const w of room.walls) {
    const [a, b, h] = [w.p0, w.p1, w.height];
    seg([a[0], a[1], h], [b[0], b[1], h]);
    seg([a[0], a[1], 0], [a[0], a[1], h]);
    seg([b[0], b[1], 0], [b[0], b[1], h]);
    seg([a[0], a[1], 0], [b[0], b[1], 0]);
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(pts, 3));
  const lines = new LineSegments(geometry, new LineBasicMaterial({ color: ROOM_COLOUR.clone() }));
  lines.name = "room outline";
  return lines;
}

/** A name with the naming confidence when there is one: "chair" or "chair 87 %". */
export function labelText(entry: Pick<ObjectEntry, "name" | "cls_confidence">): string {
  if (entry.cls_confidence === null) return entry.name;
  return `${entry.name} ${Math.round(entry.cls_confidence * 100)} %`;
}

/** What a label needs from the page: an element factory (the real `document` fits). */
export interface LabelDocument {
  createElement(tag: "div"): Pick<HTMLElement, "textContent" | "className" | "dataset">;
}

/** A label element for an object, built as text. */
export function makeLabel(
  doc: LabelDocument,
  id: number,
  entry: Pick<ObjectEntry, "name" | "cls_confidence">,
): Pick<HTMLElement, "textContent" | "className" | "dataset"> {
  const el = doc.createElement("div");
  el.className = "label";
  el.textContent = labelText(entry);
  el.dataset.objectId = String(id);
  return el;
}
