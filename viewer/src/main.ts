// The viewer's entry point. Task 3: load the bundle this page is served from and show what it is, or why it
// cannot be read. Every string from the bundle is inserted as text (textContent), never as markup.
import { BundleLoadError, loadBundle } from "./bundle/load";

function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (node === null) throw new Error(`index.html has no #${id}`);
  return node as T;
}

async function main(): Promise<void> {
  const header = el<HTMLElement>("header");
  const notes = el<HTMLUListElement>("notes");
  const error = el<HTMLParagraphElement>("error");
  try {
    const loaded = await loadBundle(new URL("./", window.location.href));
    const b = loaded.bundle;
    header.textContent = `${b.scene} · program ${b.program_sha.slice(0, 12)} · ${b.splat.count.toLocaleString("en")} Gaussians`;
    for (const note of loaded.notes) {
      const li = document.createElement("li");
      li.textContent = note;
      notes.append(li);
    }
  } catch (e) {
    error.textContent = e instanceof BundleLoadError ? e.message : `unexpected error: ${String(e)}`;
    error.hidden = false;
  }
}

void main();
