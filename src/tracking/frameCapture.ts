/**
 * One immutable input image per tracking step.
 *
 * A live <video> element can present a new frame between two synchronous
 * inference calls, so pose and hands could see different pixels while sharing
 * a timestamp. A WebCodecs `VideoFrame` constructed from the element pins the
 * currently presented frame. It references the decoder's (usually GPU) buffer
 * instead of copying pixels, so it is cheap; it MUST be closed after use.
 *
 * Falls back to the live source when VideoFrame is unavailable or construction
 * fails (the step is then reported as `shared: false`).
 */

export type CapturedFrame = {
  image: TexImageSource;
  width: number;
  height: number;
  /** true = a pinned immutable frame; false = the live source (may advance). */
  shared: boolean;
  captureMs: number;
  /** Releases the pinned frame. Idempotent. */
  release(): void;
};

type VideoFrameCtor = new (source: CanvasImageSource, init?: { timestamp?: number }) => VideoFrame;

function liveSize(source: TexImageSource): { width: number; height: number } {
  if (typeof HTMLVideoElement !== "undefined" && source instanceof HTMLVideoElement) {
    return { width: source.videoWidth, height: source.videoHeight };
  }
  if ("displayWidth" in source) return { width: source.displayWidth, height: source.displayHeight };
  if ("width" in source && "height" in source) return { width: Number(source.width), height: Number(source.height) };
  return { width: 0, height: 0 };
}

export function captureFrame(source: TexImageSource, timestampMs: number, enabled = true): CapturedFrame {
  const t0 = performance.now();
  const Ctor = (globalThis as { VideoFrame?: VideoFrameCtor }).VideoFrame;
  const isVideo = typeof HTMLVideoElement !== "undefined" && source instanceof HTMLVideoElement;
  if (enabled && Ctor && isVideo) {
    try {
      const frame = new Ctor(source as HTMLVideoElement, { timestamp: Math.round(timestampMs * 1000) });
      let open = true;
      return {
        image: frame,
        width: frame.displayWidth,
        height: frame.displayHeight,
        shared: true,
        captureMs: performance.now() - t0,
        release: () => {
          if (open) {
            open = false;
            frame.close();
          }
        },
      };
    } catch {
      // e.g. no decoded frame yet — use the live element for this step.
    }
  }
  return { image: source, ...liveSize(source), shared: false, captureMs: 0, release: () => {} };
}
