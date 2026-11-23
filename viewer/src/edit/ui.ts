// The edit panel (S5-R6): the notice, the selected object's x, y and yaw, Move, Undo, the pending list and Export;
// and the drag gestures on the canvas: drag the selected box to move it on the floor at its height, drag its yaw
// handle's tip to turn it. A drag shows a transient preview and becomes one move on release. The pose maths, the
// export and the name live in state.ts, export.ts and name.ts; this file only binds them to the page. Every string
// goes in as text. A loaded edit file (Task 10) replaces the draft with its moves as a preview; what it holds that the
// preview cannot show is listed, and Export waits until the preview is cleared.
import type { Pose } from "../bundle/types";
import { ExportRefused, exportEdits } from "./export";
import { EditFileRefused, NOT_PREVIEWED_HINT, previewEditFile } from "./load";
import { EditRefused, type EditState, PREVIEW_NOTICE, yawDegOf, yawQuatWxyz } from "./state";

/** The part of the World the panel drives. */
export interface EditView {
  readonly selected: number | null;
  pick(u: number, v: number): number | null;
  floorHit(u: number, v: number, z: number): [number, number] | null;
  handleTipPx(): [number, number] | null;
  /** The world height the yaw handle is drawn at (the box top), or null when it is hidden. */
  handleTipZ(): number | null;
  showHandle(id: number | null): void;
  setPreview(poses: ReadonlyMap<number, Pose>): void;
}

export interface EditElements {
  notice: HTMLElement;
  disabled: HTMLElement;
  target: HTMLElement;
  fields: HTMLFieldSetElement;
  x: HTMLInputElement;
  y: HTMLInputElement;
  yaw: HTMLInputElement;
  move: HTMLButtonElement;
  undo: HTMLButtonElement;
  exportButton: HTMLButtonElement;
  pending: HTMLUListElement;
  status: HTMLElement;
  /** Load an edit file (a file input), clear its preview, and the operations it holds that are not previewed. */
  file: HTMLInputElement;
  clear: HTMLButtonElement;
  loaded: HTMLUListElement;
}

/** A pointer within this many pixels of the handle's tip turns the object instead of moving it. */
const HANDLE_PX = 10;
/** Pointer travel (px) below which a press is a click, not a drag. */
const DRAG_PX = 4;

interface Gesture {
  kind: "move" | "turn";
  id: number;
  z: number;
  /** The height of the plane the pointer is read on: the object's centre for a move, the handle's for a turn. */
  planeZ: number;
  /** Grab offset (object centre minus the floor hit) for a move. */
  off: [number, number];
  x: number;
  y: number;
  yaw: number;
  travel: number;
  lastU: number;
  lastV: number;
}

/** A file's text, or the reason it could not be read (deferred 232: an unreadable file is not an unhandled error). */
export async function readFileText(f: {
  name: string;
  text(): Promise<string>;
}): Promise<{ text: string } | { error: string }> {
  try {
    return { text: await f.text() };
  } catch (e) {
    return { error: `could not read ${f.name}: ${e instanceof Error ? e.message : String(e)}` };
  }
}

export class EditPanel {
  private gesture: Gesture | null = null;

  constructor(
    private readonly el: EditElements,
    private readonly state: EditState,
    private readonly view: EditView,
    private readonly names: ReadonlyMap<number, string>,
    /** Saves the export as a file (Blob download on the page). */
    private readonly save: (filename: string, text: string) => void,
    private readonly now: () => Date = () => new Date(),
    private readonly zone: () => string = () => Intl.DateTimeFormat().resolvedOptions().timeZone,
  ) {
    el.notice.textContent = PREVIEW_NOTICE;
    if (!state.editEnabled) {
      el.disabled.textContent = state.editDisabledReason ?? "editing is disabled for this bundle";
      el.disabled.hidden = false;
    }
    el.move.addEventListener("click", () => this.moveFromFields());
    for (const input of [el.x, el.y, el.yaw]) {
      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") this.moveFromFields();
      });
    }
    el.undo.addEventListener("click", () => {
      this.state.undo();
      this.refresh("undone");
    });
    el.exportButton.addEventListener("click", () => this.exportNow());
    el.file.disabled = !state.editEnabled;
    el.file.addEventListener("change", () => {
      const f = el.file.files?.[0];
      if (f === undefined) return;
      void readFileText(f).then((r) => {
        if ("text" in r) {
          this.loadFile(f.name, r.text);
          return;
        }
        el.file.value = "";
        this.refresh(r.error, true);
      });
    });
    el.clear.addEventListener("click", () => {
      this.state.clearPreview();
      el.file.value = "";
      this.refresh("the loaded file was cleared; the draft is back");
    });
    this.refresh(state.draftError ?? (state.pending.length > 0 ? "draft restored" : ""));
  }

  /** While the page swaps worlds no edit file can be loaded (B-I1); editing a disabled bundle stays off. */
  setBusy(busy: boolean): void {
    this.el.file.disabled = busy || !this.state.editEnabled;
  }

  /** The selection changed: fill the fields with the object's shown pose and say whether it can be moved. */
  selectionChanged(): void {
    this.refresh(null);
  }

  /** Pointer down at canvas pixel (u, v): true when the edit takes the gesture (the camera then does not turn). */
  pointerDown(u: number, v: number): boolean {
    const id = this.view.selected;
    if (id === null || this.state.movability(id) !== null) return false;
    const pose = this.state.shownPose(id);
    if (pose === null) return false;
    const [x, y, z] = pose.pos;
    const yaw = yawDegOf(pose);
    const tip = this.view.handleTipPx();
    const base = { id, z, planeZ: z, x, y, yaw, travel: 0, lastU: u, lastV: v, off: [0, 0] as [number, number] };
    if (tip !== null && Math.hypot(tip[0] - u, tip[1] - v) <= HANDLE_PX) {
      // read the pointer on the plane the handle is drawn in, so pressing on its tip does not turn the object (C-4)
      this.gesture = { ...base, kind: "turn", planeZ: this.view.handleTipZ() ?? z };
      return true;
    }
    if (this.view.pick(u, v) !== id) return false;
    const hit = this.view.floorHit(u, v, z);
    if (hit === null) return false;
    this.gesture = { ...base, kind: "move", off: [x - hit[0], y - hit[1]] };
    return true;
  }

  pointerMove(u: number, v: number): void {
    const g = this.gesture;
    if (g === null) return;
    g.travel += Math.abs(u - g.lastU) + Math.abs(v - g.lastV);
    g.lastU = u;
    g.lastV = v;
    if (g.kind === "move") {
      const hit = this.view.floorHit(u, v, g.z);
      if (hit === null) return;
      g.x = hit[0] + g.off[0];
      g.y = hit[1] + g.off[1];
    } else {
      // the object's centre (x, y) and the pointer on the handle's plane: the turn is about z, so heights do not count
      const hit = this.view.floorHit(u, v, g.planeZ);
      if (hit === null) return;
      g.yaw = (Math.atan2(hit[1] - g.y, hit[0] - g.x) * 180) / Math.PI;
    }
    const [w, qx, qy, qz] = yawQuatWxyz(g.yaw);
    const previews = this.state.previewPoses();
    previews.set(g.id, { pos: [g.x, g.y, g.z], xyzw: [qx, qy, qz, w] });
    this.view.setPreview(previews);
    this.fillFields(g.x, g.y, g.yaw);
  }

  /** Pointer up: a drag becomes one move; a press without travel changes nothing. */
  pointerUp(): void {
    const g = this.gesture;
    this.gesture = null;
    if (g === null) return;
    if (g.travel < DRAG_PX) {
      this.refresh(null);
      return;
    }
    this.tryMove(g.id, g.x, g.y, g.yaw);
  }

  pointerCancel(): void {
    if (this.gesture === null) return;
    this.gesture = null;
    this.refresh(null);
  }

  get dragging(): boolean {
    return this.gesture !== null;
  }

  private moveFromFields(): void {
    const id = this.view.selected;
    if (id === null) return;
    this.tryMove(id, this.el.x.valueAsNumber, this.el.y.valueAsNumber, this.el.yaw.valueAsNumber);
  }

  private tryMove(id: number, x: number, y: number, yaw: number): void {
    try {
      const m = this.state.move(id, x, y, yaw);
      this.refresh(`moved ${this.names.get(id) ?? id} to (${m.pos[0]}, ${m.pos[1]}), yaw ${m.yaw_deg}°`);
    } catch (e) {
      if (!(e instanceof EditRefused)) throw e;
      this.refresh(e.message, true);
    }
  }

  private exportNow(): void {
    try {
      const out = exportEdits(this.state, this.now(), this.zone());
      this.save(out.filename, out.text);
      this.refresh(`exported ${out.filename}; apply it with world2 edit --edits <file>`);
    } catch (e) {
      if (!(e instanceof ExportRefused)) throw e;
      this.refresh(e.message, true);
    }
  }

  /** Preview an edit file's moves; a file the viewer refuses leaves the state as it was. */
  loadFile(filename: string, text: string): void {
    try {
      const p = previewEditFile(text, this.state);
      this.state.loadPreview(p.name, p.moves, p.unpreviewed);
      const shown = `${p.moves.length} move${p.moves.length === 1 ? "" : "s"} previewed`;
      const not = p.unpreviewed.length === 0 ? "" : `, ${p.unpreviewed.length} not previewed`;
      this.refresh(`loaded ${filename} (${p.name}): ${shown}${not}`);
    } catch (e) {
      if (!(e instanceof EditFileRefused)) throw e;
      this.el.file.value = "";
      this.refresh(`${filename} was not loaded: ${e.message}`, true);
    }
  }

  private fillFields(x: number, y: number, yaw: number): void {
    this.el.x.value = String(Math.round(x * 1e5) / 1e5);
    this.el.y.value = String(Math.round(y * 1e5) / 1e5);
    this.el.yaw.value = String(Math.round(yaw * 1e4) / 1e4);
  }

  /** Redraw everything from the state; `message` (null: keep the current one) goes in the status line. */
  private refresh(message: string | null, error = false): void {
    const { el, state, view } = this;
    view.setPreview(state.previewPoses());
    const id = view.selected;
    const why = id === null ? null : state.movability(id);
    const movable = id !== null && why === null;
    view.showHandle(movable ? id : null);
    el.fields.disabled = !movable;
    el.move.disabled = !movable;
    if (id === null) el.target.textContent = state.editEnabled ? "Select an object to move it." : "";
    else el.target.textContent = `${this.names.get(id) ?? `object ${id}`}${why === null ? "" : ` — ${why}`}`;
    const pose = id === null ? null : state.shownPose(id);
    if (pose !== null) this.fillFields(pose.pos[0], pose.pos[1], yawDegOf(pose));
    else for (const input of [el.x, el.y, el.yaw]) input.value = "";
    const pending = state.pending;
    el.pending.replaceChildren(
      ...pending.map((m) => {
        const li = el.pending.ownerDocument.createElement("li");
        li.dataset.objectId = String(m.id);
        li.textContent = `${this.names.get(m.id) ?? m.id}: (${m.pos[0]}, ${m.pos[1]}), yaw ${m.yaw_deg}°`;
        return li;
      }),
    );
    el.undo.disabled = !state.editEnabled || pending.length === 0;
    const blocked = state.exportBlockedReason();
    el.exportButton.disabled = !state.editEnabled || pending.length === 0 || blocked !== null;
    el.exportButton.title = blocked ?? "";
    const loaded = state.loaded;
    el.clear.hidden = loaded === null;
    el.loaded.hidden = loaded === null || loaded.unpreviewed.length === 0;
    const doc = el.loaded.ownerDocument;
    const item = (text: string, kind: string): HTMLLIElement => {
      const li = doc.createElement("li");
      li.dataset.kind = kind;
      li.textContent = text;
      return li;
    };
    el.loaded.replaceChildren(
      ...(loaded?.unpreviewed ?? []).map((t) => item(t, "op")),
      ...(loaded !== null && loaded.unpreviewed.length > 0 ? [item(NOT_PREVIEWED_HINT, "hint")] : []),
    );
    if (message !== null) {
      el.status.textContent = message;
      el.status.dataset.kind = error ? "error" : "info";
    }
  }
}
