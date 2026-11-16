// The viewer's entry point (S5-R3): load the bundle this page is served from, draw its splat with box, name and
// room overlays, orbit and fly cameras, a floor grid, an object list and a header that identifies the scene.
// Every string from the bundle is inserted as text (textContent), never as markup.
import { WebGLRenderer } from "three";
import { BundleLoadError, loadBundle } from "./bundle/load";
import type { LoadedBundle } from "./bundle/types";
import type { FlyInput } from "./camera/fly";
import { SparkBackend } from "./render/spark";
import { makeLabel } from "./scene/overlays";
import { World } from "./scene/world";
import { installTestHook } from "./testhook";
import { renderHeader } from "./ui/header";
import { ObjectList } from "./ui/objects";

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

function viewSize(canvas: HTMLCanvasElement): [number, number] {
  return [Math.max(1, Math.round(canvas.clientWidth)), Math.max(1, Math.round(canvas.clientHeight))];
}

async function main(): Promise<void> {
  const canvas = el<HTMLCanvasElement>("canvas");
  const labelLayer = el<HTMLDivElement>("labels");
  const fps = el<HTMLDivElement>("fps");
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
  let resolveReady: () => void = () => undefined;
  const ready = new Promise<void>((r) => {
    resolveReady = r;
  });
  installTestHook(window, {
    ready,
    state: () => ({
      scene: loaded?.bundle.scene ?? "",
      program_sha: loaded?.bundle.program_sha ?? "",
      frame: 0,
      rollout: null,
      camera: world.mode,
      pending: [],
      gaussians: world.backend.gaussianCount(),
    }),
  });

  loaded = await loadBundle(new URL("./", window.location.href));
  const bundle = loaded.bundle;
  const notes = el<HTMLUListElement>("notes");
  for (const note of loaded.notes) {
    if (note === bundle.rollouts_note) continue; // the header shows it
    const li = document.createElement("li");
    li.textContent = note;
    notes.append(li);
  }
  await world.load(loaded);
  renderHeader(el("header"), bundle, world.backend.gaussianCount());

  // object list ↔ boxes
  const objects = new ObjectList(el("objects"), bundle.objects, (id) => select(world.selected === id ? null : id));
  function select(id: number | null): void {
    world.select(id);
    objects.setSelected(world.selected);
  }

  // names, as text, one per box
  const labels = new Map<number, HTMLElement>();
  for (const o of bundle.objects) {
    if (!world.boxes.has(o.id)) continue;
    const label = makeLabel(document, o.id, o) as HTMLElement;
    labels.set(o.id, label);
    labelLayer.append(label);
  }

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
  const showMode = (): void => {
    orbitButton.setAttribute("aria-pressed", String(world.mode === "orbit"));
    flyButton.setAttribute("aria-pressed", String(world.mode === "fly"));
  };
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

  // pointer: drag turns (orbit) or looks (fly); a click selects the box under it
  let drag: { id: number; x: number; y: number; moved: number } | null = null;
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, moved: 0 };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (drag === null || drag.id !== e.pointerId) return;
    const [dx, dy] = [e.clientX - drag.x, e.clientY - drag.y];
    drag = { ...drag, x: e.clientX, y: e.clientY, moved: drag.moved + Math.abs(dx) + Math.abs(dy) };
    world.drag(dx, dy);
  });
  canvas.addEventListener("pointerup", (e) => {
    if (drag === null || drag.id !== e.pointerId) return;
    if (drag.moved < CLICK_PX) {
      const r = canvas.getBoundingClientRect();
      select(world.pick(e.clientX - r.left, e.clientY - r.top));
    }
    drag = null;
  });
  canvas.addEventListener("pointercancel", () => {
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
    const k = e.key.toLowerCase();
    if (!KEYS.has(k) || e.target instanceof HTMLInputElement || e.altKey || e.ctrlKey || e.metaKey) return;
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
  const frame = (now: number): void => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    resize();
    if (world.mode === "fly" && world.fly !== null && held.size > 0) world.fly.move(flyInput(), dt);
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
      resolveReady();
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

main().catch(showError);
