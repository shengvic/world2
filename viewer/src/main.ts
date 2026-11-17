// The viewer's entry point (S5-R3): load the bundle this page is served from, draw its splat with box, name and
// room overlays, orbit and fly cameras, a floor grid, an object list and a header that identifies the scene; and
// replay a rollout (S5-R4) with a control strip, its keys and the robot camera; and preview object moves and export
// them as a `world2.edits/1` file (S5-R6); show a track's clip frame-stepped beside the replay and, for a bundle
// with both worlds of an edit, toggle before/after in place (Task 10). Every string from the bundle is inserted as
// text (textContent), never as markup.
import { WebGLRenderer } from "three";
import {
  BenchRun,
  benchParams,
  browserInfo,
  buildRecord,
  orbitAzimuth,
  publishRecord,
  sha256Hex,
  webglRenderer,
} from "./bench";
import { BundleLoadError, loadBundle, loadTrack, loadWorld } from "./bundle/load";
import type { LoadedBundle, Track } from "./bundle/types";
import type { FlyInput } from "./camera/fly";
import { EditState, type EditStorage } from "./edit/state";
import { EditPanel } from "./edit/ui";
import { SparkBackend } from "./render/spark";
import { Playback, TimelineView } from "./replay/timeline";
import { ClipPanel } from "./replay/video";
import { makeLabel } from "./scene/overlays";
import { nextTrack } from "./scene/swap";
import { World } from "./scene/world";
import { installTestHook } from "./testhook";
import { renderHeader } from "./ui/header";
import { ObjectList } from "./ui/objects";
import { fillRollouts, type Side, WorldToggle } from "./ui/worlds";

/** The canvas clear colour (r, g, b in 0..255); the smoke test reads it from data-clear-color. */
const CLEAR: [number, number, number] = [16, 19, 24];
/** A pointer that moves less than this (px) between down and up is a click (selects), not a drag. */
const CLICK_PX = 4;

function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (node === null) throw new Error(`index.html has no #${id}`);
  return node as T;
}

function showError(e: unknown): void {
  const error = el<HTMLParagraphElement>("error");
  error.textContent = e instanceof BundleLoadError ? e.message : `unexpected error: ${String(e)}`;
  error.hidden = false;
}

/** Save `text` as a download named `filename` (a Blob URL, revoked after a while). */
function downloadText(filename: string, text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

function viewSize(canvas: HTMLCanvasElement): [number, number] {
  return [Math.max(1, Math.round(canvas.clientWidth)), Math.max(1, Math.round(canvas.clientHeight))];
}

async function main(): Promise<void> {
  const canvas = el<HTMLCanvasElement>("canvas");
  const labelLayer = el<HTMLDivElement>("labels");
  const fps = el<HTMLDivElement>("fps");
  // ?bench=1 (S5-R7): a 1280 x 720 canvas, set by CSS, and a fixed orbit; the pixel ratio below is 1 in every mode
  const benchOpts = benchParams(window.location.href);
  if (benchOpts.on) document.body.classList.add("bench");
  const [w0, h0] = viewSize(canvas);

  const renderer = new WebGLRenderer({ canvas, antialias: false });
  renderer.setPixelRatio(1); // one drawing-buffer pixel per CSS pixel: the camera's cx cy are in these pixels
  renderer.setSize(w0, h0, false);
  renderer.setClearColor((CLEAR[0] << 16) | (CLEAR[1] << 8) | CLEAR[2], 1);
  canvas.dataset.clearColor = CLEAR.join(",");
  const world = new World({
    width: w0,
    height: h0,
    backend: (scene, root) => SparkBackend.create(renderer, scene, root),
  });

  let loaded: LoadedBundle | null = null;
  let track: Track | null = null;
  let playback: Playback | null = null;
  let edits: EditState | null = null;
  /** The world shown of a bundle with both worlds of an edit; null for a bundle with one. */
  let side: Side | null = null;
  let resolveReady: () => void = () => undefined;
  const ready = new Promise<void>((resolve, reject) => {
    resolveReady = resolve;
    failReady = reject; // a page that fails to load rejects ready instead of leaving it pending (119)
  });
  ready.catch(() => undefined); // the page reports the failure on #error; only a waiting test needs the rejection
  installTestHook(window, {
    ready,
    state: () => ({
      scene: loaded?.bundle.scene ?? "",
      program_sha: loaded?.bundle.program_sha ?? "",
      frame: world.frame,
      rollout: track?.name ?? null,
      camera: world.mode,
      world: side,
      pending: edits?.pending ?? [],
      gaussians: world.backend.gaussianCount(),
      piece_loads: world.pieceLoads,
    }),
    seek: (k) => {
      try {
        if (playback === null) throw new Error("no rollout is loaded");
        playback.seekFrame(k);
        world.applyTime(playback.tau);
        clip.frame(world.frame);
        timeline.update();
        world.render(); // drawn here, not on the next animation frame: a hidden tab runs none (138)
        return Promise.resolve();
      } catch (e) {
        return Promise.reject(e); // a bad frame rejects; it never throws at the caller (138)
      }
    },
    boxCornersPx: () => ({ frame: world.frame, corners: world.cornersPx() }),
    setOverlayFault: (kind) => world.setOverlayFault(kind),
  });
  const timeline = new TimelineView(
    {
      play: el("play"),
      back: el("step-back"),
      forward: el("step-forward"),
      scrub: el("scrub"),
      speed: el("speed"),
      counter: el("frame-counter"),
      blocked: el("frame-blocked"),
      marks: el("blocked-marks"),
    },
    () => {
      if (playback !== null) world.applyTime(playback.tau);
      clip.frame(world.frame);
    },
  );
  const clip = new ClipPanel(
    { panel: el("clip"), note: el("clip-note"), video: el<HTMLVideoElement>("clip-video") },
    { fetcher: (u) => fetch(u), createUrl: (b) => URL.createObjectURL(b), revokeUrl: (u) => URL.revokeObjectURL(u) },
  );
  timeline.setPlayback(null, []);

  const opened = await loadBundle(new URL("./", window.location.href));
  side = opened.bundle.worlds === undefined || opened.bundle.worlds === null ? null : "after";
  loaded = opened;
  let bundle = loaded.bundle;
  const notes = el<HTMLUListElement>("notes");
  for (const note of loaded.notes) {
    if (note === bundle.rollouts_note) continue; // the header shows it
    const li = document.createElement("li");
    li.textContent = note;
    notes.append(li);
  }
  await world.load(loaded);
  const gaussianTotal = world.backend.gaussianCount();
  // the bench record names the served bundle.json by its SHA-256, fetched from the same origin the page came from
  const benchHash = benchOpts.on
    ? fetch(new URL("bundle.json", loaded.base), { cache: "no-store" })
        .then((r) => r.arrayBuffer())
        .then(sha256Hex)
    : null;
  renderHeader(el("header"), bundle, world.backend.gaussianCount(), side);

  // edits (S5-R6): pending moves over the program poses, a draft in localStorage, the panel
  const editState = new EditState({
    scene: bundle.scene,
    programSha: bundle.program_sha,
    editEnabled: bundle.edit_enabled,
    editDisabledReason: bundle.edit_disabled_reason,
    objects: bundle.objects,
    poses: new Map(loaded.program.objects.map((o) => [o.id, o.pose])),
    storage: (): EditStorage => window.localStorage,
  });
  edits = editState;
  const editPanel = new EditPanel(
    {
      notice: el("edit-notice"),
      disabled: el("edit-disabled"),
      target: el("edit-target"),
      fields: el("edit-fields"),
      x: el("edit-x"),
      y: el("edit-y"),
      yaw: el("edit-yaw"),
      move: el("edit-move"),
      undo: el("edit-undo"),
      exportButton: el("edit-export"),
      pending: el("edit-pending"),
      status: el("edit-status"),
      file: el("edit-file"),
      clear: el("edit-clear"),
      loaded: el("edit-loaded"),
    },
    editState,
    world,
    new Map(bundle.objects.map((o) => [o.id, o.name])),
    downloadText,
  );

  // object list ↔ boxes
  const listObjects = (): ObjectList =>
    new ObjectList(el("objects"), bundle.objects, (id) => select(world.selected === id ? null : id));
  let objects = listObjects();
  function select(id: number | null): void {
    world.select(id);
    objects.setSelected(world.selected);
    editPanel.selectionChanged();
  }

  // names, as text, one per box
  const labels = new Map<number, HTMLElement>();
  const buildLabels = (): void => {
    labels.clear();
    labelLayer.replaceChildren();
    for (const o of bundle.objects) {
      if (!world.boxes.has(o.id)) continue;
      const label = makeLabel(document, o.id, o) as HTMLElement;
      labels.set(o.id, label);
      labelLayer.append(label);
    }
  };
  buildLabels();

  // switches and camera buttons
  const check = (id: string, apply: (v: boolean) => void): void => {
    const box = el<HTMLInputElement>(id);
    apply(box.checked);
    box.addEventListener("change", () => apply(box.checked));
  };
  check("show-boxes", (v) => world.setBoxesVisible(v));
  check("show-names", (v) => {
    labelLayer.hidden = !v;
  });
  check("show-room", (v) => world.setRoomVisible(v));
  check("show-grid", (v) => world.setGridVisible(v));
  const orbitButton = el<HTMLButtonElement>("cam-orbit");
  const flyButton = el<HTMLButtonElement>("cam-fly");
  const robotButton = el<HTMLButtonElement>("cam-robot");
  const showMode = (): void => {
    orbitButton.setAttribute("aria-pressed", String(world.mode === "orbit"));
    flyButton.setAttribute("aria-pressed", String(world.mode === "fly"));
    robotButton.setAttribute("aria-pressed", String(world.mode === "robot"));
    robotButton.disabled = track === null;
  };
  robotButton.addEventListener("click", () => {
    world.setMode("robot");
    showMode();
  });
  orbitButton.addEventListener("click", () => {
    world.setMode("orbit");
    showMode();
  });
  flyButton.addEventListener("click", () => {
    world.setMode("fly");
    showMode();
  });
  el<HTMLButtonElement>("cam-reset").addEventListener("click", () => {
    world.reset();
    showMode();
  });

  // replay: the rollout list; the first rollout is loaded at frame 0
  const rolloutSelect = el<HTMLSelectElement>("rollout");
  fillRollouts(rolloutSelect, bundle.rollouts);
  const base = loaded.base;
  let opening = 0; // the latest openRollout wins: an earlier one still loading drops its track (B-I1, 137)
  const openRollout = async (name: string): Promise<void> => {
    const mine = ++opening;
    const entry = bundle.rollouts.find((r) => r.name === name);
    const got = entry === undefined ? null : await loadTrack(base, entry);
    if (mine !== opening) return;
    track = got;
    playback = track === null ? null : new Playback(track.t);
    world.setTrack(track);
    timeline.setPlayback(playback, track?.blocked ?? []);
    rolloutSelect.value = entry?.name ?? "";
    showMode();
    void clip.open(base, entry?.media ?? null, entry?.frames ?? 0).then(() => clip.frame(world.frame));
  };
  rolloutSelect.addEventListener("change", () => {
    openRollout(rolloutSelect.value).catch(showError);
  });
  const firstRollout = bundle.rollouts[0];
  if (firstRollout !== undefined) await openRollout(firstRollout.name);
  else showMode();

  // before/after (ruling 4): the other world of the bundle in place; the camera stays, the track follows
  let swapping = false;
  const toggle = new WorldToggle(
    { section: el("worlds"), before: el("world-before"), after: el("world-after"), shown: el("world-shown") },
    (to) => {
      if (side === null || to === side || swapping) return;
      swapping = true;
      const busy = (on: boolean): void => {
        toggle.busy(on);
        rolloutSelect.disabled = on || bundle.rollouts.length === 0;
        editPanel.setBusy(on);
      };
      busy(true);
      showWorld(to)
        .catch(showError)
        .finally(() => {
          swapping = false;
          busy(false);
        });
    },
  );
  toggle.show(side, bundle.program_sha);
  const showWorld = async (to: Side): Promise<void> => {
    // the track and frame shown now, read before the swap drops the track
    playback?.pause();
    const was = bundle.rollouts.find((r) => r.name === track?.name);
    const from = was === undefined ? null : { origin: was.origin, frame: world.frame };
    const next = await loadWorld(opened, to, (u) => fetch(u));
    await world.swap(next);
    loaded = next;
    bundle = next.bundle;
    renderHeader(el("header"), bundle, world.backend.gaussianCount(), to);
    toggle.show(to, bundle.program_sha);
    objects = listObjects();
    objects.setSelected(world.selected);
    editPanel.selectionChanged();
    buildLabels();
    world.setRoomVisible(el<HTMLInputElement>("show-room").checked);
    world.setBoxesVisible(el<HTMLInputElement>("show-boxes").checked);
    fillRollouts(rolloutSelect, bundle.rollouts);
    const pick = nextTrack(from, bundle.rollouts);
    await openRollout(pick?.name ?? "");
    if (playback !== null && pick !== null) {
      playback.seekFrame(pick.frame);
      world.applyTime(playback.tau);
      clip.frame(world.frame);
      timeline.update();
    }
    side = to; // last: the test hook reports the new world once it is shown whole
  };

  // pointer: drag turns (orbit) or looks (fly); a click selects the box under it; on the selected movable box a
  // drag moves it, and on its handle's tip it turns it (the edit panel takes those gestures)
  let drag: { id: number; x: number; y: number; moved: number; edit: boolean } | null = null;
  const local = (e: PointerEvent): [number, number] => {
    const r = canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, moved: 0, edit: editPanel.pointerDown(...local(e)) };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (drag === null || drag.id !== e.pointerId) return;
    const [dx, dy] = [e.clientX - drag.x, e.clientY - drag.y];
    drag = { ...drag, x: e.clientX, y: e.clientY, moved: drag.moved + Math.abs(dx) + Math.abs(dy) };
    if (drag.edit) editPanel.pointerMove(...local(e));
    else world.drag(dx, dy);
  });
  canvas.addEventListener("pointerup", (e) => {
    if (drag === null || drag.id !== e.pointerId) return;
    if (drag.edit) editPanel.pointerUp();
    else if (drag.moved < CLICK_PX) select(world.pick(...local(e)));
    drag = null;
  });
  canvas.addEventListener("pointercancel", () => {
    if (drag?.edit === true) editPanel.pointerCancel();
    drag = null;
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      world.wheel(e.deltaY);
    },
    { passive: false },
  );

  // keys (fly mode): W A S D move, Q E down and up
  const held = new Set<string>();
  const KEYS = new Set(["w", "a", "s", "d", "q", "e"]);
  window.addEventListener("keydown", (e) => {
    // replay keys, except where the key already means something: text and form fields, and Space or Enter on a button
    const t = e.target;
    const field = t instanceof HTMLInputElement || t instanceof HTMLSelectElement || t instanceof HTMLTextAreaElement;
    const onButton = t instanceof HTMLButtonElement && (e.key === " " || e.key === "Enter");
    if (!field && !onButton && !e.altKey && !e.ctrlKey && !e.metaKey && timeline.key(e.key)) {
      e.preventDefault();
      return;
    }
    const k = e.key.toLowerCase();
    if (!KEYS.has(k) || field || e.altKey || e.ctrlKey || e.metaKey) return;
    held.add(k);
  });
  window.addEventListener("keyup", (e) => held.delete(e.key.toLowerCase()));
  window.addEventListener("blur", () => held.clear());
  const flyInput = (): FlyInput => {
    const on = (k: string): number => (held.has(k) ? 1 : 0);
    return { forward: on("w") - on("s"), right: on("d") - on("a"), up: on("e") - on("q") };
  };

  // size follows the page
  const resize = (): void => {
    const [w, h] = viewSize(canvas);
    if (w === world.width && h === world.height) return;
    renderer.setSize(w, h, false);
    world.resize(w, h);
  };
  new ResizeObserver(resize).observe(canvas);

  // the frame loop
  let last = performance.now();
  let frames = 0;
  let fpsSince = last;
  let first = true;
  let bench: BenchRun | null = null;
  let benchAzimuth0 = 0;
  let benchFirstS = 0;
  let benchOver = false;
  const finishBench = (run: BenchRun): void => {
    const hash = benchHash;
    if (hash === null) return;
    hash
      .then((bundleHash) => {
        const gl = renderer.getContext();
        const nav = navigator as Navigator & { userAgentData?: { brands?: { brand: string; version: string }[] } };
        publishRecord(
          document,
          window,
          el("bench-result"),
          buildRecord({
            durationS: run.durationS,
            frameMs: run.frameMs,
            firstFrameS: benchFirstS,
            gaussians: gaussianTotal,
            bundleHash,
            browser: browserInfo(nav),
            webglRenderer: webglRenderer(gl),
            window: { innerWidth: window.innerWidth, innerHeight: window.innerHeight },
            devicePixelRatio: window.devicePixelRatio,
          }),
        );
      })
      .catch(showError);
  };
  const frame = (now: number): void => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    resize();
    if (world.mode === "fly" && world.fly !== null && held.size > 0) world.fly.move(flyInput(), dt);
    if (playback?.playing === true) {
      playback.tick(dt);
      world.applyTime(playback.tau);
      clip.frame(world.frame);
      timeline.update();
    }
    if (benchOpts.on && !benchOver && !first) {
      if (bench === null) {
        bench = new BenchRun(benchOpts.durationS);
        world.setMode("orbit");
        benchAzimuth0 = world.orbit.azimuth;
      }
      world.orbit.azimuth = orbitAzimuth(benchAzimuth0, bench.tick(now), benchOpts.durationS);
      if (bench.done) {
        benchOver = true;
        finishBench(bench);
      }
    }
    world.render();
    if (!labelLayer.hidden) {
      for (const [id, px] of world.labelPixels()) {
        const label = labels.get(id);
        if (label === undefined) continue;
        label.hidden = px === null;
        if (px !== null) label.style.transform = `translate(-50%, -100%) translate(${px[0]}px, ${px[1]}px)`;
      }
    }
    frames += 1;
    if (now - fpsSince >= 1000) {
      fps.textContent = `${Math.round((frames * 1000) / (now - fpsSince))} fps`;
      frames = 0;
      fpsSince = now;
    }
    if (first) {
      first = false;
      benchFirstS = performance.now() / 1000;
      resolveReady();
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

/** Rejects the test hook's ready (set once main has made it). */
let failReady: (e: unknown) => void = () => undefined;

main().catch((e: unknown) => {
  showError(e);
  failReady(e);
});
