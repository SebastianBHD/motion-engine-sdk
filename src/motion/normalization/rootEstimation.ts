/**
 * Approximate camera-relative pelvis position from a single RGB image.
 *
 * Body world keypoints are pelvis-centered, so they cannot express jumping or
 * stepping. We recover translation from the image instead:
 *
 *   metersPerPixel = |torso (x,y) in world meters| / |torso in image pixels|
 *
 * Both lengths are the projection onto the image plane, so foreshortening
 * cancels to first order. With a pinhole model the distance is then
 * focalPx · metersPerPixel. x/y are decent; z depends on the assumed field of
 * view and is only a coarse estimate — NOT sensor depth.
 */
import type { Vec3 } from "@/math/types";
import { midpoint } from "@/math/vec3";
import { imagePointToCanonical } from "../canonicalCoordinates";
import type { RawBody } from "@/tracking/types/RawTrackingFrame";
import type { RootMotion } from "../types";

export function estimateRootPosition(
  body: RawBody,
  image: { width: number; height: number },
  hfovDeg: number,
): RootMotion | null {
  const { width, height } = image;
  if (!(width > 0 && height > 0)) return null;
  const k = body.keypoints;

  const hipImg = { x: (k.leftHip.image.x + k.rightHip.image.x) / 2, y: (k.leftHip.image.y + k.rightHip.image.y) / 2 };
  const shImg = {
    x: (k.leftShoulder.image.x + k.rightShoulder.image.x) / 2,
    y: (k.leftShoulder.image.y + k.rightShoulder.image.y) / 2,
  };
  const torsoPx = Math.hypot((shImg.x - hipImg.x) * width, (shImg.y - hipImg.y) * height);

  const hipW: Vec3 = midpoint(k.leftHip.world, k.rightHip.world);
  const shW: Vec3 = midpoint(k.leftShoulder.world, k.rightShoulder.world);
  const torsoM = Math.hypot(shW.x - hipW.x, shW.y - hipW.y);

  if (!(torsoPx > 4) || !(torsoM > 0.05)) return null;

  const hfov = (hfovDeg * Math.PI) / 180;
  const focalPx = width / 2 / Math.tan(hfov / 2);
  const depth = focalPx * (torsoM / torsoPx);
  if (!Number.isFinite(depth) || depth <= 0 || depth > 20) return null;

  const position = imagePointToCanonical(hipImg.x, hipImg.y, width, height, depth, hfov);
  const confidence = Math.min(
    k.leftHip.confidence,
    k.rightHip.confidence,
    k.leftShoulder.confidence,
    k.rightShoulder.confidence,
  );
  return { position, confidence };
}
