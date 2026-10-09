/**
 * THE canonical coordinate system of the motion domain. Every MotionObservation
 * (and every RawTrackingFrame `world` value) uses it. No other module may
 * reinterpret axes.
 *
 *   Handedness : right-handed
 *   Units      : meters
 *   +X         : the subject's ANATOMICAL LEFT (when facing the camera this is
 *                the camera's right side of an UNMIRRORED image)
 *   +Y         : up (opposite to image-down)
 *   +Z         : the subject's forward when facing the camera, i.e. toward the camera
 *   Origin     : BodyPose / HandPose → pelvis (hip midpoint).
 *                RootMotion         → the camera (approximate).
 *
 * The axes are camera-aligned (they do not rotate with the body). Body yaw is
 * therefore visible in the joint positions; ML preprocessing may choose to
 * yaw-normalize later.
 *
 * This matches the glTF / VRM humanoid convention (model faces +Z, its left
 * is +X), so a standard rig's rest pose needs no basis change.
 *
 * Mirroring: display mirroring is a presentation concern ONLY and never enters
 * this module. There is intentionally no "mirrored" parameter anywhere in the
 * motion pipeline.
 */
import type { Vec3 } from "@/math/types";

export const CANONICAL_LEFT: Readonly<Vec3> = Object.freeze({ x: 1, y: 0, z: 0 });
export const CANONICAL_UP: Readonly<Vec3> = Object.freeze({ x: 0, y: 1, z: 0 });
export const CANONICAL_FORWARD: Readonly<Vec3> = Object.freeze({ x: 0, y: 0, z: 1 });

/**
 * Converts a vector from the standard camera OPTICAL frame (the convention
 * used by OpenCV and most pose estimators for camera-aligned 3D output):
 *   x → image right, y → image down, z → away from the camera (into the scene)
 * into canonical axes. This is a 180° rotation about X (determinant +1), so it
 * never mirrors: a left hand stays a left hand.
 *
 * It is valid for an UNMIRRORED image of a subject facing the camera: the
 * subject's left then appears on the image right, i.e. canonical +X.
 */
export function fromCameraOpticalFrame(v: Vec3): Vec3 {
  return { x: v.x, y: negate(v.y), z: negate(v.z) };
}

/** −v without producing −0 (JSON cannot represent −0; frames must round-trip exactly). */
const negate = (v: number) => (v === 0 ? 0 : -v);

/**
 * Normalized image coordinates (x right, y down, both ∈ [0, 1] of the
 * UNMIRRORED source frame) → canonical meters on a plane at `depth` meters
 * from a pinhole camera with horizontal field of view `hfovRad`.
 * Returns camera-relative canonical coordinates (camera at origin, subject at −Z).
 */
export function imagePointToCanonical(
  u: number,
  v: number,
  imageWidth: number,
  imageHeight: number,
  depth: number,
  hfovRad: number,
): Vec3 {
  const focalPx = imageWidth / 2 / Math.tan(hfovRad / 2);
  const xPx = (u - 0.5) * imageWidth;
  const yPx = (v - 0.5) * imageHeight;
  return fromCameraOpticalFrame({ x: (xPx / focalPx) * depth, y: (yPx / focalPx) * depth, z: depth });
}
