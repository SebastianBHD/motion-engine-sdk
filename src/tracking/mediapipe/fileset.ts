import type { FilesetResolver } from "@mediapipe/tasks-vision";

type WasmFileset = Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>;

let cached: Promise<WasmFileset> | null = null;

/** The WASM fileset is shared between the pose and hand landmarkers. */
export function loadVisionFileset(basePath: string): Promise<WasmFileset> {
  if (!cached) {
    cached = import("@mediapipe/tasks-vision").then(({ FilesetResolver }) =>
      FilesetResolver.forVisionTasks(basePath),
    );
    cached.catch(() => {
      cached = null;
    });
  }
  return cached;
}
