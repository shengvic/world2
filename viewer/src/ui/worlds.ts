// Page helpers for a bundle's worlds (S5 Task 10, ruling 4): the rollout list, rebuilt when the toggle shows the
// other world, and the toggle's two buttons. The plans themselves (pieces, the track after a toggle) are in
// scene/swap.ts; main.ts wires these to the World.
import type { RolloutEntry } from "../bundle/types";

export type Side = "before" | "after";

/** Fill the rollout list with `rollouts` (names go in as text); it is disabled when there is none. */
export function fillRollouts(select: HTMLSelectElement, rollouts: readonly RolloutEntry[]): void {
  const doc = select.ownerDocument;
  select.replaceChildren(
    ...rollouts.map((r) => {
      const o = doc.createElement("option");
      o.value = r.name;
      o.textContent = `${r.name} (${r.frames} frames${r.blocked_steps > 0 ? `, ${r.blocked_steps} blocked` : ""})`;
      return o;
    }),
  );
  select.disabled = rollouts.length === 0;
}

export interface ToggleElements {
  section: HTMLElement;
  before: HTMLButtonElement;
  after: HTMLButtonElement;
  shown: HTMLElement;
}

/** The before/after buttons: shown only for a bundle with both worlds; disabled while a swap runs. */
export class WorldToggle {
  constructor(
    private readonly el: ToggleElements,
    onPick: (side: Side) => void,
  ) {
    el.before.addEventListener("click", () => onPick("before"));
    el.after.addEventListener("click", () => onPick("after"));
  }

  show(side: Side | null, programSha: string): void {
    this.el.section.hidden = side === null;
    if (side === null) return;
    this.el.before.setAttribute("aria-pressed", String(side === "before"));
    this.el.after.setAttribute("aria-pressed", String(side === "after"));
    this.el.shown.textContent = `${side === "before" ? "before the edit" : "after the edit"}: program ${programSha.slice(0, 12)}`;
  }

  busy(on: boolean): void {
    this.el.before.disabled = on;
    this.el.after.disabled = on;
  }
}
