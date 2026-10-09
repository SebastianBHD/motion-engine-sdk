/**
 * @internal Injection seams for tests (fake tracker, backends, camera, clock). Production code never passes these;
 * they are not part of the public API.
 */
import type { CameraConstraints, CameraInfo } from "@/camera/CameraManager";
import type { BodyActionBackend } from "@/perception/bodyActions/runtime/OnnxBodyActionBackend";
import type { HandGestureBackend } from "@/perception/handGestures/runtime/OnnxHandGestureBackend";
import type { TrackerConfig } from "@/runtime/composition";
import type { MotionTracker } from "@/tracking/types/MotionTracker";
import type { AssetUrls } from "./assets";

export interface CameraLike {
  readonly stream: MediaStream | null;
  start(video: HTMLVideoElement, constraints: CameraConstraints): Promise<CameraInfo>;
  stop(): void;
}

export interface EngineDeps {
  createTracker?: (config: TrackerConfig) => MotionTracker;
  createBodyBackend?: (assets: AssetUrls) => BodyActionBackend;
  loadBodyMetadata?: (assets: AssetUrls) => Promise<unknown>;
  createHandBackend?: (assets: AssetUrls) => HandGestureBackend;
  loadHandMetadata?: (assets: AssetUrls) => Promise<unknown>;
  camera?: CameraLike;
  createVideo?: () => HTMLVideoElement;
  /** Base for resolving relative asset URLs when there is no document. */
  documentBase?: string;
}
