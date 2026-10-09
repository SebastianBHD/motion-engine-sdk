import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const src = (p: string) => fileURLToPath(new URL(`../../src/${p}`, import.meta.url));

/** Dev harness: imports the SDK from source; the copied assets live in ./public/motion-engine (see playwright.config.ts). */
export default defineConfig({
  root: fileURLToPath(new URL(".", import.meta.url)),
  resolve: {
    alias: [
      { find: "motion-engine-sdk/debug", replacement: src("debug/index.ts") },
      { find: "motion-engine-sdk", replacement: src("index.ts") },
      { find: /^@\//, replacement: src("") },
    ],
  },
  server: { strictPort: true },
});
