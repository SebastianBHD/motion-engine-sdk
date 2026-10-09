import type { PoseLandmarker } from "@mediapipe/tasks-vision";
import type { MPPoseResult } from "./MediaPipeAdapter";
import { loadVisionFileset } from "./fileset";
import type { PoseModelVariant } from "./config";

/** Thin lifecycle wrapper around MediaPipe's PoseLandmarker (VIDEO mode, 1 person). */
export class MediaPipePoseTracker {
  private landmarker: PoseLandmarker | null = null;
  delegate: "GPU" | "CPU" = "CPU";

  constructor(
    private readonly wasmPath: string,
    private readonly modelUrl: string,
    readonly model: PoseModelVariant,
    private readonly preferGpu: boolean,
  ) {}

  async initialize(): Promise<void> {
    const { PoseLandmarker } = await import("@mediapipe/tasks-vision");
    const fileset = await loadVisionFileset(this.wasmPath);
    const create = (delegate: "GPU" | "CPU") =>
      PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: this.modelUrl, delegate },
        runningMode: "VIDEO",
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputSegmentationMasks: false,
      });
    if (this.preferGpu) {
      try {
        this.landmarker = await create("GPU");
        this.delegate = "GPU";
        return;
      } catch (err) {
        console.warn("[tracking] Pose GPU delegate unavailable, falling back to CPU", err);
      }
    }
    this.landmarker = await create("CPU");
    this.delegate = "CPU";
  }

  detect(source: TexImageSource, timestamp: number): MPPoseResult | null {
    if (!this.landmarker) return null;
    // The synchronous overload returns a copy that stays valid after the call.
    return this.landmarker.detectForVideo(source, timestamp);
  }

  dispose(): void {
    this.landmarker?.close();
    this.landmarker = null;
  }
}
