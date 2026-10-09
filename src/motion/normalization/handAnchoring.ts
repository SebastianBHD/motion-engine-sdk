/**
 * Where to place a hand's 3D shape in body space.
 *
 * The hand tracker's 3D landmarks are centred on the hand (they give its SHAPE,
 * not its position). Anchoring the hand at the body model's 3D wrist looks
 * fine when the arm is clearly visible, but that wrist is often displaced when
 * the hands are near the camera or face — two hands visibly touching in the
 * image ended up far apart. The hand tracker's IMAGE landmarks are precise, so
 * the anchor is computed from the hand's image position instead:
 *
 *   mpp       = |shoulder line in world (x,y)| / |shoulder line in pixels|
 *   D         = focalPx · mpp                         (shoulder depth, pinhole)
 *   factor    = (D − Δz) / D, Δz = wristZ − shoulderZ (hands nearer the camera look bigger)
 *   anchor.xy = shoulderCentre.xy + imageOffset(px) · mpp · factor   (image y down → −Y)
 *   anchor.z  = wristZ                                  (depth from the body model)
 *
 * Two hands touching in the image therefore touch in body space too.
 * Tracker-agnostic: uses only RawTrackingFrame + the normalized body.
 */
import type { Vec2, Vec3 } from "@/math/types";
import { HAND_ANCHORING } from "@/tracking/trackingThresholds";
import type { RawBody } from "@/tracking/types/RawTrackingFrame";
import type { BodyPose } from "../types";

export type ImageScale = {
  /** meters per pixel at the shoulders' depth */
  metersPerPixel: number;
  /** shoulder depth from the camera (pinhole estimate), meters */
  shoulderDepth: number;
  shoulderCenterImagePx: Vec2;
  shoulderCenterWorld: Vec3;
};

/** Image→body-space scale from the shoulders, or null if they are not usable. */
export function imageScaleFromShoulders(
  raw: RawBody,
  body: BodyPose,
  image: { width: number; height: number },
  hfovDeg: number,
): ImageScale | null {
  const C = HAND_ANCHORING;
  const ls = raw.keypoints.leftShoulder;
  const rs = raw.keypoints.rightShoulder;
  if (!(ls.confidence >= C.SHOULDER_VISIBILITY && rs.confidence >= C.SHOULDER_VISIBILITY)) return null;
  if (!(image.width > 0 && image.height > 0)) return null;
  const px = (p: Vec2) => ({ x: p.x * image.width, y: p.y * image.height });
  const a = px(ls.image);
  const b = px(rs.image);
  const widthPx = Math.hypot(a.x - b.x, a.y - b.y);
  const L = body.leftShoulder.position;
  const R = body.rightShoulder.position;
  const widthM = Math.hypot(L.x - R.x, L.y - R.y); // projected onto the image plane, like the pixels
  if (!(widthPx >= C.MIN_SHOULDER_WIDTH_PX) || !(widthM > 0.05)) return null;
  const metersPerPixel = widthM / widthPx;
  const focalPx = image.width / 2 / Math.tan((hfovDeg * Math.PI) / 360);
  return {
    metersPerPixel,
    shoulderDepth: focalPx * metersPerPixel,
    shoulderCenterImagePx: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 },
    shoulderCenterWorld: { x: (L.x + R.x) / 2, y: (L.y + R.y) / 2, z: (L.z + R.z) / 2 },
  };
}

/** Body-space wrist position of a hand from its image position (see module docs). */
export function projectHandWrist(
  wristImage: Vec2,
  wristZ: number,
  scale: ImageScale,
  image: { width: number; height: number },
): Vec3 | null {
  const C = HAND_ANCHORING;
  const dxPx = wristImage.x * image.width - scale.shoulderCenterImagePx.x;
  const dyPx = wristImage.y * image.height - scale.shoulderCenterImagePx.y;
  const dz = wristZ - scale.shoulderCenterWorld.z; // + = nearer the camera
  const factor = Math.min(
    C.MAX_PERSPECTIVE_FACTOR,
    Math.max(C.MIN_PERSPECTIVE_FACTOR, (scale.shoulderDepth - dz) / scale.shoulderDepth),
  );
  const k = scale.metersPerPixel * factor;
  const out = {
    // Unmirrored image: right = subject's left = +X; image down = −Y.
    x: scale.shoulderCenterWorld.x + dxPx * k,
    y: scale.shoulderCenterWorld.y - dyPx * k,
    z: wristZ,
  };
  return Number.isFinite(out.x) && Number.isFinite(out.y) && Number.isFinite(out.z) ? out : null;
}
