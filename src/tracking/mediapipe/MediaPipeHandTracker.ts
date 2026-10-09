import type { HandLandmarker } from "@mediapipe/tasks-vision";
import type { MPHandResult } from "./MediaPipeAdapter";
import { loadVisionFileset } from "./fileset";

/** Thin lifecycle wrapper around MediaPipe's HandLandmarker (VIDEO mode, 2 hands). */
export class MediaPipeHandTracker {
  private landmarker: HandLandmarker | null = null;
  delegate: "GPU" | "CPU" = "CPU";

  constructor(
    private readonly wasmPath: string,
    private readonly modelUrl: string,
    private readonly preferGpu: boolean,
  ) {}

  async initialize(): Promise<void> {
    const { HandLandmarker } = await import("@mediapipe/tasks-vision");
    const fileset = await loadVisionFileset(this.wasmPath);
    const create = (delegate: "GPU" | "CPU") =>
      HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: this.modelUrl, delegate },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    if (this.preferGpu) {
      try {
        this.landmarker = await create("GPU");
        this.delegate = "GPU";
        return;
      } catch (err) {
        console.warn("[tracking] Hand GPU delegate unavailable, falling back to CPU", err);
      }
    }
    this.landmarker = await create("CPU");
    this.delegate = "CPU";
  }

  detect(source: TexImageSource, timestamp: number): MPHandResult | null {
    if (!this.landmarker) return null;
    return this.landmarker.detectForVideo(source, timestamp);
  }

  dispose(): void {
    this.landmarker?.close();
    this.landmarker = null;
  }
}
