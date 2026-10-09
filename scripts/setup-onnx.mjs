/** Copy the exact installed WASM build; no runtime CDN and no cross-origin isolation required. */
import { copyFile, mkdir } from "node:fs/promises";
const root = new URL("../", import.meta.url);
await mkdir(new URL("public/onnxruntime/", root), { recursive: true });
for (const file of ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
  await copyFile(new URL(`node_modules/onnxruntime-web/dist/${file}`, root), new URL(`public/onnxruntime/${file}`, root));
}
console.log("[assets] ONNX Runtime WASM copied → public/onnxruntime");
