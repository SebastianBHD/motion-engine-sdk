import type { FilesetResolver } from "@mediapipe/tasks-vision";

type WasmFileset = Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>;

const cache = new Map<string, Promise<WasmFileset>>();

/** The WASM fileset is shared between the pose and hand landmarkers (one load per base path). */
export function loadVisionFileset(basePath: string): Promise<WasmFileset> {
  let loading = cache.get(basePath);
  if (!loading) {
    loading = import("@mediapipe/tasks-vision").then(({ FilesetResolver }) => FilesetResolver.forVisionTasks(basePath));
    cache.set(basePath, loading);
    loading.catch(() => cache.delete(basePath));
  }
  return loading;
}
