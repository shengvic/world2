// After `vite build`: write dist/build-info.json, which the exporter copies into bundle.json's `viewer`
// block (ruling 5, I10): the commit, whether viewer/ had uncommitted changes, and the lockfile's sha256.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";

const git = (...args) => execFileSync("git", args, { encoding: "utf8" });
const info = {
  commit: git("rev-parse", "HEAD").trim(),
  dirty: git("status", "--porcelain", "--", ".").trim() !== "",
  lock_sha256: createHash("sha256").update(readFileSync("package-lock.json")).digest("hex"),
};
writeFileSync("dist/build-info.json", `${JSON.stringify(info, null, 2)}\n`);
console.log(`dist/build-info.json: ${JSON.stringify(info)}`);
