// The robot during replay (S5-R4): a wire cylinder of the program robot's radius and camera height, standing on the
// floor at the recorded base pose, with a line along its heading (+x of the base frame). Line geometry only, so it
// needs no light; the world hides it in the robot camera, which sits inside it.
import { BufferGeometry, Color, Float32BufferAttribute, Group, LineBasicMaterial, LineSegments } from "three";
import type { Robot } from "../bundle/types";

export const ROBOT_COLOUR = new Color(0xff7a59);
/** `RobotSpec` defaults (src/world2/sim/robots.py) when the program leaves them out. */
export const DEFAULT_RADIUS = 0.3;
export const DEFAULT_HEIGHT = 0.6;
const SEGMENTS = 24;

export function robotSize(robot?: Pick<Robot, "radius" | "camera_height">): { radius: number; height: number } {
  return { radius: robot?.radius ?? DEFAULT_RADIUS, height: robot?.camera_height ?? DEFAULT_HEIGHT };
}

/** A pose node (place it with overlays.setPose) holding the robot's outline in its base frame (z-up, x forward). */
export function makeRobotMarker(robot?: Pick<Robot, "radius" | "camera_height">): Group {
  const { radius: r, height: h } = robotSize(robot);
  const pts: number[] = [];
  for (let i = 0; i < SEGMENTS; i += 1) {
    const [a0, a1] = [(2 * Math.PI * i) / SEGMENTS, (2 * Math.PI * (i + 1)) / SEGMENTS];
    const [x0, y0, x1, y1] = [r * Math.cos(a0), r * Math.sin(a0), r * Math.cos(a1), r * Math.sin(a1)];
    pts.push(x0, y0, 0, x1, y1, 0, x0, y0, h, x1, y1, h);
    if (i % 6 === 0) pts.push(x0, y0, 0, x0, y0, h);
  }
  pts.push(0, 0, h, 1.5 * r, 0, h); // heading
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(pts, 3));
  const lines = new LineSegments(geometry, new LineBasicMaterial({ color: ROBOT_COLOUR.clone() }));
  lines.name = "robot outline";
  const node = new Group();
  node.name = "robot";
  node.add(lines);
  return node;
}
