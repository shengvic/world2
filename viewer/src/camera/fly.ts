// The fly camera (S5-R3): a position with a heading and a pitch. Keys move it (forward along the view, right and
// up), drag looks around, the wheel changes the field of view. z is up.
import type { OpenCvCamera, Vec3 } from "../bundle/types";
import { type FreeControl, lookAtOpenCv } from "./free";

const DEG = Math.PI / 180;
const MAX_PITCH = 89 * DEG;
const LOOK_PER_PX = 0.004; // rad
const ZOOM_PER_UNIT = 0.001;
const MIN_FOV = 15;
const MAX_FOV = 100;
/** Metres per second at full key press. */
export const FLY_SPEED = 1.5;

export interface FlyInput {
  forward: number;
  right: number;
  up: number;
}

export class FlyControl implements FreeControl {
  position: Vec3;
  /** Radians about z, from +x. */
  yaw: number;
  /** Radians above the horizontal. */
  pitch: number;
  fovDeg: number;

  constructor(position: Vec3, yaw: number, pitch: number, fovDeg: number) {
    this.position = [...position];
    this.yaw = yaw;
    this.pitch = Math.min(MAX_PITCH, Math.max(-MAX_PITCH, pitch));
    this.fovDeg = fovDeg;
  }

  /** Stand at `eye` looking at `target` (for switching from the orbit camera without a jump). */
  static from(eye: Vec3, target: Vec3, fovDeg: number): FlyControl {
    const d = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
    const n = Math.hypot(d[0] as number, d[1] as number, d[2] as number);
    // the eye on the target has no direction: look level along +x rather than take NaN from 0 / 0
    const pitch = n < 1e-9 ? 0 : Math.asin((d[2] as number) / n);
    return new FlyControl(eye, Math.atan2(d[1] as number, d[0] as number), pitch, fovDeg);
  }

  forward(): Vec3 {
    const c = Math.cos(this.pitch);
    return [c * Math.cos(this.yaw), c * Math.sin(this.yaw), Math.sin(this.pitch)];
  }

  /** Right in the image, horizontal. */
  right(): Vec3 {
    return [Math.sin(this.yaw), -Math.cos(this.yaw), 0];
  }

  move(input: FlyInput, dt: number): void {
    const [f, r] = [this.forward(), this.right()];
    const s = FLY_SPEED * dt;
    for (let i = 0; i < 3; i += 1) {
      this.position[i] =
        (this.position[i] as number) + s * (input.forward * (f[i] as number) + input.right * (r[i] as number));
    }
    this.position[2] += s * input.up;
  }

  /** Drag by (dx, dy) pixels: right turns right, down looks down. */
  look(dx: number, dy: number): void {
    this.yaw -= dx * LOOK_PER_PX;
    this.pitch = Math.min(MAX_PITCH, Math.max(-MAX_PITCH, this.pitch - dy * LOOK_PER_PX));
  }

  /** Wheel by dy: negative narrows the field of view (zooms in). */
  wheel(dy: number): void {
    this.fovDeg = Math.min(MAX_FOV, Math.max(MIN_FOV, this.fovDeg * Math.exp(dy * ZOOM_PER_UNIT)));
  }

  toOpenCv(w: number, h: number): OpenCvCamera {
    const f = this.forward();
    const p = this.position;
    return lookAtOpenCv(p, [p[0] + f[0], p[1] + f[1], p[2] + f[2]], this.fovDeg, w, h);
  }
}
