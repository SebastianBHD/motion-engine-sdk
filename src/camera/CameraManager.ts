/**
 * Webcam lifecycle (getUserMedia). Knows nothing about tracking or rendering.
 * Frames stay in the browser: the stream is only attached to a local <video>.
 */

export type CameraInfo = {
  deviceId: string | null;
  label: string;
  width: number;
  height: number;
  frameRate: number | null;
};

export class CameraError extends Error {
  constructor(
    message: string,
    readonly code: "insecure-context" | "unsupported" | "permission-denied" | "not-found" | "busy" | "unknown",
  ) {
    super(message);
  }
}

export type CameraConstraints = {
  deviceId?: string | null;
  /** Used when no deviceId is given. Default "user". */
  facingMode?: "user" | "environment";
  width?: number;
  height?: number;
  frameRate?: number;
};

export class CameraManager {
  private currentStream: MediaStream | null = null;
  private video: HTMLVideoElement | null = null;

  /** The live stream (for a consumer-rendered preview), or null. */
  get stream(): MediaStream | null {
    return this.currentStream;
  }

  get active(): boolean {
    return !!this.currentStream && this.currentStream.getVideoTracks().some((t) => t.readyState === "live");
  }

  async start(video: HTMLVideoElement, constraints: CameraConstraints = {}): Promise<CameraInfo> {
    if (typeof window !== "undefined" && !window.isSecureContext) {
      throw new CameraError("Camera access requires HTTPS (or http://localhost).", "insecure-context");
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new CameraError("This browser does not support getUserMedia.", "unsupported");
    }
    this.stop();

    const { deviceId, facingMode = "user", width = 1280, height = 720, frameRate = 30 } = constraints;
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode }),
          width: { ideal: width },
          height: { ideal: height },
          frameRate: { ideal: frameRate },
        },
      });
    } catch (err) {
      throw toCameraError(err);
    }

    this.currentStream = stream;
    this.video = video;
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await waitForMetadata(video);
    await video.play();

    const track = stream.getVideoTracks()[0];
    const settings = track?.getSettings() ?? {};
    return {
      deviceId: settings.deviceId ?? null,
      label: track?.label ?? "camera",
      // The decoded frame size is the truth (settings can disagree after rotation/cropping).
      width: video.videoWidth || settings.width || 0,
      height: video.videoHeight || settings.height || 0,
      frameRate: settings.frameRate ?? null,
    };
  }

  stop(): void {
    this.currentStream?.getTracks().forEach((t) => t.stop());
    this.currentStream = null;
    if (this.video) {
      this.video.pause();
      this.video.srcObject = null;
      this.video = null;
    }
  }

  /** Video input devices. Labels are only populated after permission was granted. */
  static async listDevices(): Promise<MediaDeviceInfo[]> {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter((d) => d.kind === "videoinput");
  }
}

function waitForMetadata(video: HTMLVideoElement): Promise<void> {
  if (video.readyState >= HTMLMediaElement.HAVE_METADATA && video.videoWidth > 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const onLoaded = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new CameraError("The camera stream could not be decoded.", "unknown"));
    };
    const cleanup = () => {
      video.removeEventListener("loadedmetadata", onLoaded);
      video.removeEventListener("error", onError);
    };
    video.addEventListener("loadedmetadata", onLoaded);
    video.addEventListener("error", onError);
  });
}

function toCameraError(err: unknown): CameraError {
  const name = (err as DOMException)?.name;
  switch (name) {
    case "NotAllowedError":
    case "SecurityError":
      return new CameraError("Camera permission was denied. Allow it in the browser's site settings.", "permission-denied");
    case "NotFoundError":
    case "OverconstrainedError":
      return new CameraError("No matching camera was found.", "not-found");
    case "NotReadableError":
    case "AbortError":
      return new CameraError("The camera is in use by another application.", "busy");
    default:
      return new CameraError((err as Error)?.message ?? "Unknown camera error.", "unknown");
  }
}
