// The rollout clip (S5 Task 10, ruling 5): a track's `media` (its rgb.mp4) shown beside the replay, frame-stepped.
// The <video> is never played (paused, muted, no controls): on each frame change it seeks to the middle of that
// frame, so the clip shows the frame the replay shows. The clip is fetched whole and shown from a Blob object URL of
// type video/mp4 (the server has no Range support, and the page's CSP allows media from blob: only). A clip that
// cannot be fetched or decoded leaves a short note and no console error.

/** The clip time (s) of frame k: the middle of the frame, k clamped to the clip; null when the clip has no length. */
export function clipTime(frame: number, frames: number, duration: number): number | null {
  if (!Number.isFinite(duration) || duration <= 0 || frames < 1) return null;
  const k = Math.max(0, Math.min(Math.floor(frame), frames - 1));
  return ((k + 0.5) * duration) / frames;
}

/** The part of an HTMLVideoElement the lock uses. */
export interface ClipElement {
  readonly readyState: number;
  readonly duration: number;
  currentTime: number;
  addEventListener(type: "loadedmetadata" | "seeked" | "error", fn: () => void): void;
  removeEventListener(type: "loadedmetadata" | "seeked" | "error", fn: () => void): void;
}

/** HAVE_METADATA: the duration is known. */
const HAVE_METADATA = 1;

/** Keeps one clip on the frame asked for last: waits for the metadata and runs one seek at a time. */
export class VideoLock {
  private wanted: number | null = null;
  private shown: number | null = null;
  private seeking = false;
  private disposed = false;
  private readonly onMeta = () => this.seek();
  private readonly onSeeked = () => {
    this.seeking = false;
    this.seek();
  };

  constructor(
    private readonly el: ClipElement,
    private readonly frames: number,
  ) {
    el.addEventListener("loadedmetadata", this.onMeta);
    el.addEventListener("seeked", this.onSeeked);
  }

  /** Show frame k (the replay's frame). */
  show(frame: number): void {
    this.wanted = frame;
    this.seek();
  }

  dispose(): void {
    this.disposed = true;
    this.el.removeEventListener("loadedmetadata", this.onMeta);
    this.el.removeEventListener("seeked", this.onSeeked);
  }

  private seek(): void {
    if (this.disposed || this.seeking || this.wanted === null || this.wanted === this.shown) return;
    if (this.el.readyState < HAVE_METADATA) return;
    const t = clipTime(this.wanted, this.frames, this.el.duration);
    if (t === null) return;
    this.shown = this.wanted;
    this.seeking = true;
    this.el.currentTime = t;
  }
}

/** The page elements of the clip panel. */
export interface ClipPanelElements {
  /** `hidden` as the DOM types it (a boolean, or "until-found"); the panel only writes booleans. */
  panel: { hidden: boolean | string };
  note: { textContent: string | null; hidden: boolean | string };
  video: ClipElement & { src: string; removeAttribute(name: string): void; load(): void };
}

export interface ClipPanelDeps {
  fetcher: (url: string) => Promise<Response>;
  createUrl: (blob: Blob) => string;
  revokeUrl: (url: string) => void;
}

export const CLIP_DECODE_NOTE = "this browser cannot decode the clip (H.264 MP4)";

/** The clip panel: one clip at a time, opened on each track change. */
export class ClipPanel {
  private url: string | null = null;
  private lock: VideoLock | null = null;
  /** Bumped on every open, so a fetch that finishes after the track changed is dropped. */
  private token = 0;
  private readonly onError = () => this.say(CLIP_DECODE_NOTE);

  constructor(
    private readonly el: ClipPanelElements,
    private readonly deps: ClipPanelDeps,
  ) {
    el.video.addEventListener("error", this.onError);
  }

  /** Show the clip `media` (a path relative to `base`; null: the track has none, so the panel hides). */
  async open(base: string, media: string | null, frames: number): Promise<void> {
    const token = ++this.token;
    this.close();
    if (media === null) {
      this.el.panel.hidden = true;
      return;
    }
    this.el.panel.hidden = false;
    this.say("loading the clip…");
    let blob: Blob;
    try {
      const res = await this.deps.fetcher(new URL(media, base).href);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      blob = new Blob([await res.arrayBuffer()], { type: "video/mp4" });
    } catch (e) {
      if (token === this.token)
        this.say(`the clip ${media} could not be loaded: ${e instanceof Error ? e.message : e}`);
      return;
    }
    if (token !== this.token) return;
    this.url = this.deps.createUrl(blob);
    this.lock = new VideoLock(this.el.video, frames);
    this.el.note.hidden = true;
    this.el.video.src = this.url;
  }

  /** The replay is at frame k. */
  frame(k: number): void {
    this.lock?.show(k);
  }

  private close(): void {
    this.lock?.dispose();
    this.lock = null;
    if (this.url !== null) {
      this.el.video.removeAttribute("src");
      this.el.video.load();
      this.deps.revokeUrl(this.url);
      this.url = null;
    }
  }

  private say(text: string): void {
    this.el.note.textContent = text;
    this.el.note.hidden = false;
  }
}
