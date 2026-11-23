// The replay timeline (S5-R4): a clock over a track's recorded times, its keys, and the control strip under the
// view (play/pause, step, scrubber, speed, frame counter). Blocked frames are marked on the scrubber by shape (a
// triangle) and colour, with a text legend, so colour alone never carries them. Every string goes in as text.
import { frameIndex } from "./track";

/** Playback speeds (× real time), slowest first; [ and ] move through them. */
export const SPEEDS = [0.25, 0.5, 1, 2, 4] as const;

export type KeyAction = "toggle" | "back" | "forward" | "home" | "end" | "slower" | "faster";

const KEYS: Record<string, KeyAction> = {
  " ": "toggle",
  ArrowLeft: "back",
  ArrowRight: "forward",
  Home: "home",
  End: "end",
  "[": "slower",
  "]": "faster",
};

/** The replay action of a key (KeyboardEvent.key), or null. */
export function keyAction(key: string): KeyAction | null {
  return KEYS[key] ?? null;
}

/** The indices of the blocked frames. */
export function blockedFrames(blocked: readonly boolean[]): number[] {
  return blocked.flatMap((b, k) => (b ? [k] : []));
}

/** The replay clock: a time τ within the track's recorded times, paused or playing at a speed. */
export class Playback {
  tau: number;
  playing = false;
  speed: number = 1;

  constructor(readonly t: readonly number[]) {
    if (t.length === 0) throw new Error("a track has at least one frame");
    this.tau = t[0] as number;
  }

  get start(): number {
    return this.t[0] as number;
  }

  get last(): number {
    return this.t[this.t.length - 1] as number;
  }

  frame(): number {
    return frameIndex(this.t, this.tau);
  }

  /** Advance by dt seconds of wall time; stops on the last frame. */
  tick(dt: number): void {
    if (!this.playing) return;
    this.tau += dt * this.speed;
    if (this.tau >= this.last) {
      this.tau = this.last;
      this.playing = false;
    }
  }

  /** Play or pause; play from the last frame starts again from the first. */
  toggle(): void {
    if (!this.playing && this.tau >= this.last) this.tau = this.start;
    this.playing = !this.playing;
  }

  pause(): void {
    this.playing = false;
  }

  seekFrame(k: number): void {
    if (!Number.isInteger(k) || k < 0 || k >= this.t.length) {
      throw new Error(`frame ${k} is outside 0 … ${this.t.length - 1}`);
    }
    this.pause();
    this.tau = this.t[k] as number;
  }

  step(d: number): void {
    this.seekFrame(Math.min(this.t.length - 1, Math.max(0, this.frame() + d)));
  }

  home(): void {
    this.seekFrame(0);
  }

  end(): void {
    this.seekFrame(this.t.length - 1);
  }

  slower(): void {
    this.speed = SPEEDS[Math.max(0, SPEEDS.indexOf(this.speed as (typeof SPEEDS)[number]) - 1)] as number;
  }

  faster(): void {
    const i = SPEEDS.indexOf(this.speed as (typeof SPEEDS)[number]);
    this.speed = SPEEDS[Math.min(SPEEDS.length - 1, i + 1)] as number;
  }

  apply(action: KeyAction): void {
    const run: Record<KeyAction, () => void> = {
      toggle: () => this.toggle(),
      back: () => this.step(-1),
      forward: () => this.step(1),
      home: () => this.home(),
      end: () => this.end(),
      slower: () => this.slower(),
      faster: () => this.faster(),
    };
    run[action]();
  }
}

/** The page elements of the control strip (index.html). */
export interface TimelineElements {
  play: HTMLButtonElement;
  back: HTMLButtonElement;
  forward: HTMLButtonElement;
  scrub: HTMLInputElement;
  speed: HTMLSelectElement;
  counter: HTMLElement;
  blocked: HTMLElement;
  marks: HTMLElement;
}

/** Shows a Playback in the control strip and turns the strip's input into Playback actions. */
export class TimelineView {
  private playback: Playback | null = null;
  private blocked: readonly boolean[] = [];

  constructor(
    private readonly el: TimelineElements,
    /** Called after every change the strip makes (the page re-applies the time). */
    private readonly changed: () => void,
  ) {
    for (const s of SPEEDS) {
      const o = document.createElement("option");
      o.value = String(s);
      o.textContent = `${s}×`;
      el.speed.append(o);
    }
    el.speed.value = "1";
    el.play.addEventListener("click", () => this.act((p) => p.toggle()));
    el.back.addEventListener("click", () => this.act((p) => p.step(-1)));
    el.forward.addEventListener("click", () => this.act((p) => p.step(1)));
    el.scrub.addEventListener("input", () => this.act((p) => p.seekFrame(Number(el.scrub.value))));
    el.speed.addEventListener("change", () =>
      this.act((p) => {
        p.speed = Number(el.speed.value);
      }),
    );
  }

  /** A new track's clock (null: no rollout); draws the blocked marks. */
  setPlayback(playback: Playback | null, blocked: readonly boolean[]): void {
    this.playback = playback;
    this.blocked = blocked;
    const T = playback?.t.length ?? 0;
    for (const c of [this.el.play, this.el.back, this.el.forward, this.el.scrub, this.el.speed]) c.disabled = T === 0;
    this.el.scrub.min = "0";
    this.el.scrub.max = String(Math.max(0, T - 1));
    this.el.scrub.step = "1";
    this.el.marks.replaceChildren();
    for (const k of blockedFrames(blocked)) {
      const mark = document.createElement("span");
      mark.className = "blocked-mark";
      mark.title = `frame ${k + 1}: blocked`;
      mark.style.left = `${T > 1 ? (100 * k) / (T - 1) : 0}%`;
      this.el.marks.append(mark);
    }
    if (playback !== null) playback.speed = Number(this.el.speed.value);
    this.update();
  }

  /** Run a key's action; true when the key was a replay key. */
  key(key: string): boolean {
    const action = keyAction(key);
    if (action === null || this.playback === null) return false;
    this.act((p) => p.apply(action));
    return true;
  }

  /** Refresh the strip from the clock (each frame while playing). */
  update(): void {
    const p = this.playback;
    if (p === null) {
      this.el.counter.textContent = "no rollout";
      this.el.blocked.textContent = "";
      return;
    }
    const k = p.frame();
    this.el.counter.textContent = `frame ${k + 1} / ${p.t.length}`;
    this.el.blocked.textContent = this.blocked[k] === true ? "▼ blocked" : "";
    this.el.play.textContent = p.playing ? "Pause" : "Play";
    this.el.play.setAttribute("aria-pressed", String(p.playing));
    if (this.el.scrub.value !== String(k)) this.el.scrub.value = String(k);
    if (this.el.speed.value !== String(p.speed)) this.el.speed.value = String(p.speed);
  }

  private act(f: (p: Playback) => void): void {
    if (this.playback === null) return;
    f(this.playback);
    this.update();
    this.changed();
  }
}
