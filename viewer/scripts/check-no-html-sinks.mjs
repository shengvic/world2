// Lint step: names from the program are inserted as text, never as markup (S5 §5.4 "Safety").
// Fails when any source file under src/ uses an HTML sink. Usage: node scripts/check-no-html-sinks.mjs [dir]
import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";

const SINKS = [
  /\.innerHTML\b/,
  /\.outerHTML\b/,
  /\binsertAdjacentHTML\b/,
  /\bdocument\.write(ln)?\b/,
  /\bcreateContextualFragment\b/,
  /\bDOMParser\b/,
  /\bsrcdoc\b/,
  /\bdangerouslySetInnerHTML\b/,
];
const EXT = /\.(ts|tsx|js|mjs|cjs)$/;

const root = process.argv[2] ?? "src";
const hits = [];
for (const entry of readdirSync(root, { recursive: true, withFileTypes: true })) {
  if (!entry.isFile() || !EXT.test(entry.name)) continue;
  const path = join(entry.parentPath, entry.name);
  readFileSync(path, "utf8")
    .split("\n")
    .forEach((line, i) => {
      for (const sink of SINKS) if (sink.test(line)) hits.push(`${relative(".", path)}:${i + 1}: ${line.trim()}`);
    });
}
if (hits.length > 0) {
  console.error(`HTML sinks found (insert text with textContent instead):\n${hits.join("\n")}`);
  process.exit(1);
}
console.log(`no HTML sinks under ${root}/`);
