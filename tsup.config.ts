import { defineConfig } from "tsup";

export default defineConfig({
  entry: { index: "src/index.ts", debug: "src/debug/index.ts" },
  format: ["esm"],
  target: "es2022",
  platform: "browser",
  dts: true,
  splitting: true,
  treeshake: true,
  sourcemap: true,
  clean: false, // dist/assets is staged separately (scripts/stage-assets.mjs)
  external: ["@mediapipe/tasks-vision"],
});
