// Vite builds the static site (relative URLs, so the bundle folder can be served from any path);
// Vitest collects only tests/**/*.test.ts (the Playwright specs under e2e/ are not unit tests).
import { defineConfig } from "vitest/config";

export default defineConfig({
  base: "./",
  build: { outDir: "dist", emptyOutDir: true, sourcemap: false },
  test: { include: ["tests/**/*.test.ts"] },
});
