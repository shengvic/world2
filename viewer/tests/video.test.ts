// S5 Task 10, ruling 5: the rollout clip, frame-stepped to the replay. The <video> is never played: on each frame
// change its currentTime is set to the middle of that frame, (min(k, frames − 1) + 0.5) · duration / frames. The lock
// waits for the metadata and coalesces seeks until `seeked`. The panel fetches the clip whole into a Blob object URL,
// revokes it when the track changes, hides itself when the track has no media, and shows a short note when the clip
// cannot be fetched or decoded.
import { describe, expect, it } from "vitest";
import { type ClipElement, ClipPanel, type ClipPanelElements, clipTime, VideoLock } from "../src/replay/video";

class FakeVideo implements ClipElement {
  readyState = 0;
  duration = Number.NaN;
  src = "";
  seeks: number[] = [];
  private t = 0;
  private readonly listeners = new Map<string, Set<() => void>>();

  get currentTime(): number {
    return this.t;
  }

  set currentTime(v: number) {
    this.t = v;
    this.seeks.push(v);
  }

  addEventListener(type: string, fn: () => void): void {
    const set = this.listeners.get(type) ?? new Set();
    set.add(fn);
    this.listeners.set(type, set);
  }

  removeEventListener(type: string, fn: () => void): void {
    this.listeners.get(type)?.delete(fn);
  }

  removeAttribute(name: string): void {
    if (name === "src") this.src = "";
  }

  load(): void {}

  fire(type: string): void {
    for (const fn of [...(this.listeners.get(type) ?? [])]) fn();
  }

  count(type: string): number {
    return this.listeners.get(type)?.size ?? 0;
  }

  metadata(duration: number): void {
    this.readyState = 1;
    this.duration = duration;
    this.fire("loadedmetadata");
  }
}

describe("clipTime", () => {
  it("is the middle of frame k", () => {
    expect(clipTime(0, 16, 2)).toBeCloseTo(0.0625, 12);
    expect(clipTime(5, 16, 2)).toBeCloseTo(0.6875, 12);
    expect(clipTime(15, 16, 2)).toBeCloseTo(1.9375, 12);
  });

  it("clamps k to the clip's frames", () => {
    expect(clipTime(40, 16, 2)).toBe(clipTime(15, 16, 2));
    expect(clipTime(-3, 16, 2)).toBe(clipTime(0, 16, 2));
  });

  it("is null when the duration or the frame count is not usable", () => {
    expect(clipTime(0, 16, Number.NaN)).toBeNull();
    expect(clipTime(0, 16, Number.POSITIVE_INFINITY)).toBeNull();
    expect(clipTime(0, 16, 0)).toBeNull();
    expect(clipTime(0, 0, 2)).toBeNull();
  });
});

describe("VideoLock", () => {
  it("waits for the metadata, then seeks to the last frame asked for", () => {
    const v = new FakeVideo();
    const lock = new VideoLock(v, 16);
    lock.show(2);
    lock.show(3);
    expect(v.seeks).toEqual([]);
    v.metadata(2);
    expect(v.seeks).toEqual([clipTime(3, 16, 2)]);
  });

  it("coalesces the frames asked for while a seek runs into one seek to the latest", () => {
    const v = new FakeVideo();
    v.metadata(2);
    const lock = new VideoLock(v, 16);
    lock.show(1);
    lock.show(2);
    lock.show(3);
    lock.show(4);
    expect(v.seeks).toEqual([clipTime(1, 16, 2)]);
    v.fire("seeked");
    expect(v.seeks).toEqual([clipTime(1, 16, 2), clipTime(4, 16, 2)]);
    v.fire("seeked");
    expect(v.seeks).toHaveLength(2); // nothing new asked for
    lock.show(4);
    expect(v.seeks).toHaveLength(2); // the same frame again: no seek
    lock.show(5);
    expect(v.seeks).toHaveLength(3);
  });

  it("removes its listeners when disposed and seeks no more", () => {
    const v = new FakeVideo();
    const lock = new VideoLock(v, 16);
    expect(v.count("loadedmetadata")).toBe(1);
    lock.dispose();
    expect(v.count("loadedmetadata") + v.count("seeked")).toBe(0);
    lock.show(3);
    v.metadata(2);
    expect(v.seeks).toEqual([]);
  });
});

function panel(fetcher: (url: string) => Promise<Response>) {
  const video = new FakeVideo();
  const els: ClipPanelElements = { panel: { hidden: true }, note: { textContent: "", hidden: true }, video };
  const created: string[] = [];
  const revoked: string[] = [];
  let n = 0;
  const p = new ClipPanel(els, {
    fetcher,
    createUrl: (b: Blob) => {
      expect(b.type).toBe("video/mp4");
      n += 1;
      const url = `blob:clip-${n}`;
      created.push(url);
      return url;
    },
    revokeUrl: (u: string) => void revoked.push(u),
  });
  return { p, els, video, created, revoked };
}

const ok = async () => new Response(new Uint8Array([0, 0, 0, 24]), { status: 200 });

describe("ClipPanel", () => {
  it("hides itself when the track has no media", async () => {
    const { p, els, created } = panel(ok);
    await p.open("http://127.0.0.1:4174/", null, 16);
    expect(els.panel.hidden).toBe(true);
    expect(created).toEqual([]);
  });

  it("shows the clip from a Blob URL of type video/mp4 and frame-steps it", async () => {
    const urls: string[] = [];
    const { p, els, video } = panel(async (u) => {
      urls.push(u);
      return ok();
    });
    await p.open("http://127.0.0.1:4174/", "media/edit-x-drive-after.mp4", 16);
    expect(urls).toEqual(["http://127.0.0.1:4174/media/edit-x-drive-after.mp4"]);
    expect(els.panel.hidden).toBe(false);
    expect(video.src).toBe("blob:clip-1");
    p.frame(3);
    video.metadata(2);
    expect(video.seeks).toEqual([clipTime(3, 16, 2)]);
  });

  it("revokes the object URL when the track changes", async () => {
    const { p, created, revoked, video } = panel(ok);
    await p.open("http://h/", "media/a.mp4", 16);
    await p.open("http://h/", "before/media/b.mp4", 16);
    expect(created).toEqual(["blob:clip-1", "blob:clip-2"]);
    expect(revoked).toEqual(["blob:clip-1"]);
    await p.open("http://h/", null, 16);
    expect(revoked).toEqual(["blob:clip-1", "blob:clip-2"]);
    expect(video.src).toBe("");
  });

  it("shows a note, and no clip, when the fetch fails", async () => {
    const { p, els, video, created } = panel(async () => new Response("no", { status: 404 }));
    await p.open("http://h/", "media/a.mp4", 16);
    expect(created).toEqual([]);
    expect(video.src).toBe("");
    expect(els.note.hidden).toBe(false);
    expect(els.note.textContent).toMatch(/could not be loaded.*404/);
  });

  it("shows a note when the browser cannot decode the clip", async () => {
    const { p, els, video } = panel(ok);
    await p.open("http://h/", "media/a.mp4", 16);
    video.fire("error");
    expect(els.note.hidden).toBe(false);
    expect(els.note.textContent).toMatch(/cannot decode/);
  });

  it("ignores a clip whose fetch finishes after the track changed", async () => {
    let release: () => void = () => undefined;
    const slow = new Promise<void>((r) => {
      release = r;
    });
    let first = true;
    const { p, video, created, revoked } = panel(async () => {
      if (first) {
        first = false;
        await slow;
      }
      return ok();
    });
    const a = p.open("http://h/", "media/a.mp4", 16);
    await p.open("http://h/", "media/b.mp4", 16);
    release();
    await a;
    expect(video.src).toBe("blob:clip-1"); // b's URL; a's was never shown
    expect(created).toEqual(["blob:clip-1"]);
    expect(revoked).toEqual([]);
  });
});
