// The object list (spec §5.4 "Look"): one row for every object of the bundle, in its order. A row says when the
// object is not drawn at this detail level and why it cannot be moved. Selecting a row selects the box, and the
// reverse (setSelected). Names go in as text.
import type { ObjectEntry } from "../bundle/types";
import { labelText } from "../scene/overlays";

export const NOT_DRAWN = "not drawn at this detail level";

/** The reason a row and the edit panel give for an object that cannot be moved (ruling 7). */
export const NOT_MOVABLE: Record<NonNullable<ObjectEntry["not_movable_reason"]>, string> = {
  articulated: "not movable: articulated",
  no_gaussians: "not movable: no Gaussians",
};

/** The notes a row carries, in order. */
export function rowNotes(o: Pick<ObjectEntry, "drawn" | "movable" | "not_movable_reason">): string[] {
  const notes: string[] = [];
  if (!o.drawn) notes.push(NOT_DRAWN);
  if (!o.movable) notes.push(o.not_movable_reason === null ? "not movable" : NOT_MOVABLE[o.not_movable_reason]);
  return notes;
}

export class ObjectList {
  private readonly buttons = new Map<number, HTMLButtonElement>();

  constructor(list: HTMLElement, objects: ObjectEntry[], onSelect: (id: number) => void) {
    const doc = list.ownerDocument;
    const rows = objects.map((o) => {
      const li = doc.createElement("li");
      const button = doc.createElement("button");
      button.type = "button";
      button.className = "object";
      button.dataset.objectId = String(o.id);
      button.setAttribute("aria-pressed", "false");
      const name = doc.createElement("span");
      name.className = "name";
      name.textContent = o.name;
      button.append(name);
      if (o.cls_confidence !== null) {
        const conf = doc.createElement("span");
        conf.className = "confidence";
        conf.textContent = labelText(o).slice(o.name.length).trim();
        button.append(conf);
      }
      for (const note of rowNotes(o)) {
        const span = doc.createElement("span");
        span.className = "note";
        span.textContent = note;
        button.append(span);
      }
      button.addEventListener("click", () => onSelect(o.id));
      this.buttons.set(o.id, button);
      li.append(button);
      return li;
    });
    list.replaceChildren(...rows);
  }

  setSelected(id: number | null): void {
    for (const [oid, b] of this.buttons) b.setAttribute("aria-pressed", String(oid === id));
    if (id !== null) this.buttons.get(id)?.scrollIntoView({ block: "nearest" });
  }
}
