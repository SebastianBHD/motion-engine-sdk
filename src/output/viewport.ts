/**
 * Mapping normalized SOURCE-image points onto a rendered element (e.g. a <video> preview or a canvas overlay).
 * Tracking data is never mirrored; mirroring the preview is purely a display choice made here.
 */
import type { Vec2 } from "./types";

export type ObjectFit = "contain" | "cover" | "fill";

export type Viewport = {
  /** Rendered size of the element's content box, CSS pixels. */
  width: number;
  height: number;
  /** Size of the source video frame (TrackingFrame.image). */
  sourceWidth: number;
  sourceHeight: number;
  /** How the source is fitted into the element (CSS object-fit; centered). Default "contain" (the <video> default). */
  fit?: ObjectFit;
  /** The preview is displayed mirrored (selfie view). Default false. */
  mirrored?: boolean;
};

/**
 * Normalized source-image point → element pixel coordinates (origin = top-left of the element's content box).
 * With "cover" the result may fall outside [0, width] × [0, height] (cropped part of the frame).
 */
export function imageToViewport(point: Vec2, viewport: Viewport): Vec2 {
  const { width, height, sourceWidth, sourceHeight, fit = "contain", mirrored = false } = viewport;
  const u = mirrored ? 1 - point.x : point.x;
  if (fit === "fill" || !(sourceWidth > 0 && sourceHeight > 0)) return { x: u * width, y: point.y * height };
  const scale = fit === "cover" ? Math.max(width / sourceWidth, height / sourceHeight) : Math.min(width / sourceWidth, height / sourceHeight);
  const drawnW = sourceWidth * scale;
  const drawnH = sourceHeight * scale;
  return { x: (width - drawnW) / 2 + u * drawnW, y: (height - drawnH) / 2 + point.y * drawnH };
}

/**
 * DOM convenience: maps onto an element using its current client size and computed object-fit. For a <video>
 * the source size defaults to its intrinsic videoWidth/videoHeight. Assumes the default centered object-position.
 */
export function imageToElement(
  point: Vec2,
  element: HTMLElement,
  options: { mirrored?: boolean; fit?: ObjectFit; sourceWidth?: number; sourceHeight?: number } = {},
): Vec2 {
  const video = typeof HTMLVideoElement !== "undefined" && element instanceof HTMLVideoElement ? element : null;
  const css = typeof getComputedStyle === "function" ? getComputedStyle(element).objectFit : "";
  const fit = options.fit ?? (css === "cover" || css === "fill" ? css : "contain");
  return imageToViewport(point, {
    width: element.clientWidth,
    height: element.clientHeight,
    sourceWidth: options.sourceWidth ?? video?.videoWidth ?? element.clientWidth,
    sourceHeight: options.sourceHeight ?? video?.videoHeight ?? element.clientHeight,
    fit,
    mirrored: options.mirrored ?? false,
  });
}
