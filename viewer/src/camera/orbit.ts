// The orbit camera (S5-R3): turns about a target at a distance; drag turns, the wheel dollies. z is up.
import type { OpenCvCamera, Vec3 } from "../bundle/types";
import { type FreeControl, lookAtOpenCv } from "./free";

const DEG = Math.PI / 180;
/** Elevation stays short of the poles so the view direction never lines up with z. */
export const MAX_ELEVATION_DEG = 89;
const TURN_PER_PX = 0.005; // rad
const DOLLY_PER_UNIT = 0.001;
const MIN_RADIUS = 0.2;
const MAX_RADIUS = 500;

export class OrbitControl implements FreeControl {
  target: Vec3;
  radius: number;
  fovDeg = 50;
  /** Radians about z, from +x. */
  azimuth: number;
  /** Radians above the horizontal plane through the target. */
  elevation: number;

  constructor(target: Vec3, radius: number, azimuthDeg = -90, elevationDeg = 35) {
    this.target = [...target];
    this.radius = radius;
    this.azimuth = azimuthDeg * DEG;
    this.elevation = elevationDeg * DEG;
  }

  /** A view of the whole floor polygon from above its centre, looking in from the −y side. */
  static framing(floorPolygon: [number, number][]): OrbitControl {
    if (floorPolygon.length === 0) return new OrbitControl([0, 0, 0.5], 5);
    let [x0, y0, x1, y1] = [Infinity, Infinity, -Infinity, -Infinity];
    for (const [x, y] of floorPolygon) {
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
    }
    const extent = Math.max(x1 - x0, y1 - y0);
    return new OrbitControl([(x0 + x1) / 2, (y0 + y1) / 2, 0.5], Math.max(1.5, 1.1 * extent));
  }

  eye(): Vec3 {
    const c = Math.cos(this.elevation);
    return [
      this.target[0] + this.radius * c * Math.cos(this.azimuth),
      this.target[1] + this.radius * c * Math.sin(this.azimuth),
      this.target[2] + this.radius * Math.sin(this.elevation),
    ];
  }

  /** Drag by (dx, dy) pixels: right turns the view about z, down raises the camera. */
  drag(dx: number, dy: number): void {
    this.azimuth -= dx * TURN_PER_PX;
    const lim = MAX_ELEVATION_DEG * DEG;
    this.elevation = Math.min(lim, Math.max(-lim, this.elevation + dy * TURN_PER_PX));
  }

  /** Wheel by dy (positive away from the scene). */
  wheel(dy: number): void {
    this.radius = Math.min(MAX_RADIUS, Math.max(MIN_RADIUS, this.radius * Math.exp(dy * DOLLY_PER_UNIT)));
  }

  toOpenCv(w: number, h: number): OpenCvCamera {
    return lookAtOpenCv(this.eye(), this.target, this.fovDeg, w, h);
  }
}
