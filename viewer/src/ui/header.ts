// The header (spec §5.4 "Look"): scene, program hash (12 characters), Gaussian count, the label overlay's status
// and the rollouts note, so a screenshot identifies what it shows. Every value goes in as text.
import type { BundleJson } from "../bundle/types";

/** The short program hash: the first 12 characters of the bundle's program_sha. */
export function shortHash(programSha: string): string {
  return programSha.slice(0, 12);
}

function field(doc: Document, name: string, text: string): HTMLSpanElement {
  const span = doc.createElement("span");
  span.className = "field";
  span.dataset.field = name;
  span.textContent = text;
  return span;
}

/**
 * Fill the header. `gaussians` is what the render backend reports for the loaded pieces; the bundle's own count
 * is shown next to it only if the two differ.
 */
export function renderHeader(
  el: HTMLElement,
  bundle: BundleJson,
  gaussians: number,
  world: "before" | "after" | null = null,
): void {
  const doc = el.ownerDocument;
  const count =
    gaussians === bundle.splat.count
      ? `${gaussians.toLocaleString("en")} Gaussians`
      : `${gaussians.toLocaleString("en")} Gaussians (bundle: ${bundle.splat.count.toLocaleString("en")})`;
  const fields = [
    field(doc, "scene", bundle.scene),
    ...(world === null ? [] : [field(doc, "world", world === "before" ? "before the edit" : "after the edit")]),
    field(doc, "hash", `program ${shortHash(bundle.program_sha)}`),
    field(doc, "gaussians", count),
    field(doc, "labels", `labels: ${bundle.labels_status}`),
  ];
  if (bundle.rollouts_note !== null) fields.push(field(doc, "rollouts-note", bundle.rollouts_note));
  el.replaceChildren(...fields);
}
