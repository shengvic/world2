// Lint step: names from the program are inserted as text, never as markup (S5 §5.4 "Safety").
// Fails when any source file under src/ uses an HTML sink. Usage: node scripts/check-no-html-sinks.mjs [dir]
import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";

// Global patterns over the whole file, so an access split over lines (el[\n "innerHTML"\n]) is found too.
const SINKS = [
  /\.innerHTML\b/g,
  /\.outerHTML\b/g,
  /\binsertAdjacentHTML\b/g,
  /\[\s*["'`](innerHTML|outerHTML|insertAdjacentHTML)["'`]\s*\]/g,
  /\bsetHTMLUnsafe\b/g,
  /\bparseHTMLUnsafe\b/g,
  /\bdocument\.write(ln)?\b/g,
  /\bcreateContextualFragment\b/g,
  /\bDOMParser\b/g,
  /\bsrcdoc\b/g,
  /\bdangerouslySetInnerHTML\b/g,
];
const EXT = /\.(ts|tsx|js|mjs|cjs)$/;

const root = process.argv[2] ?? "src";
const hits = [];
for (const entry of readdirSync(root, { recursive: true, withFileTypes: true })) {
  if (!entry.isFile() || !EXT.test(entry.name)) continue;
  const path = join(entry.parentPath, entry.name);
  const text = readFileSync(path, "utf8");
  const lines = text.split("\n");
  for (const sink of SINKS) {
    for (const m of text.matchAll(sink)) {
      const line = text.slice(0, m.index).split("\n").length;
      hits.push(`${relative(".", path)}:${line}: ${(lines[line - 1] ?? "").trim()}`);
    }
  }
}
if (hits.length > 0) {
  console.error(`HTML sinks found (insert text with textContent instead):\n${hits.join("\n")}`);
  process.exit(1);
}
console.log(`no HTML sinks under ${root}/`);
