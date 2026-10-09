/**
 * Deterministic, gesture-agnostic hand quality checks.
 *
 * These answer "is this detected hand geometrically usable?" — never "what is
 * the hand doing?". Every rule holds for ANY hand shape (open, fist, pointing,
 * …): palm geometry is rigid, fingers are never many palms long, and a hand
 * mostly outside the image is invented by the model.
 */
import type { Vec2, Vec3 } from "@/math/types";
import type { HandKeypointName } from "./types/keypoints";
import type { HandQuality, HandQualityIssue, RawKeypoint } from "./types/RawTrackingFrame";
import { HAND_QUALITY } from "./trackingThresholds";

export { HAND_QUALITY };

/** …or when any of these palm landmarks is outside the image. */
const PALM_LANDMARKS: HandKeypointName[] = ["wrist", "thumbCmc", "indexMcp", "middleMcp", "ringMcp", "pinkyMcp"];
const MCPS: HandKeypointName[] = ["indexMcp", "middleMcp", "ringMcp", "pinkyMcp"];
const SEGMENTS: Array<[HandKeypointName, HandKeypointName]> = [
  ["wrist", "thumbCmc"], ["thumbCmc", "thumbMcp"], ["thumbMcp", "thumbIp"], ["thumbIp", "thumbTip"],
  ["indexMcp", "indexPip"], ["indexPip", "indexDip"], ["indexDip", "indexTip"],
  ["middleMcp", "middlePip"], ["middlePip", "middleDip"], ["middleDip", "middleTip"],
  ["ringMcp", "ringPip"], ["ringPip", "ringDip"], ["ringDip", "ringTip"],
  ["pinkyMcp", "pinkyPip"], ["pinkyPip", "pinkyDip"], ["pinkyDip", "pinkyTip"],
];

const dist3 = (a: Vec3, b: Vec3) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
const isFinite2 = (p: Vec2) => Number.isFinite(p.x) && Number.isFinite(p.y);
const isFinite3 = (p: Vec3) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z);
const outside = (p: Vec2) => p.x < 0 || p.x > 1 || p.y < 0 || p.y > 1;

/**
 * @param image source image size in pixels (used to express the bounding box
 *   in aspect-correct units); pass {0,0} if unknown.
 */
export function assessHandQuality(
  keypoints: Record<HandKeypointName, RawKeypoint>,
  image: { width: number; height: number },
): HandQuality {
  const issues: HandQualityIssue[] = [];
  const points = Object.values(keypoints);
  const finite = points.every((k) => isFinite2(k.image) && isFinite3(k.world));
  if (!finite) issues.push("nonFinite");

  // ---- Image-space checks -------------------------------------------------
  let outsideCount = 0;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const k of points) {
    if (!isFinite2(k.image)) continue;
    if (outside(k.image)) outsideCount++;
    minX = Math.min(minX, k.image.x); maxX = Math.max(maxX, k.image.x);
    minY = Math.min(minY, k.image.y); maxY = Math.max(maxY, k.image.y);
  }
  const aspect = image.width > 0 && image.height > 0 ? image.width / image.height : 1;
  const imageSize = Number.isFinite(maxX - minX) ? Math.hypot((maxX - minX) * aspect, maxY - minY) : 0;
  const truncated = outsideCount > 0;
  const palmOutside = PALM_LANDMARKS.some((n) => isFinite2(keypoints[n].image) && outside(keypoints[n].image));
  const severelyTruncated = palmOutside || outsideCount >= HAND_QUALITY.SEVERE_OUTSIDE_COUNT;
  const tooSmall = imageSize < HAND_QUALITY.MIN_IMAGE_SIZE;
  if (truncated) issues.push("truncated");
  if (severelyTruncated) issues.push("severelyTruncated");
  if (tooSmall) issues.push("tooSmall");

  // ---- World-space geometry -----------------------------------------------
  let palmScale = 0;
  let geometryOk = finite;
  if (finite) {
    const w = keypoints.wrist.world;
    palmScale = MCPS.reduce((acc, n) => acc + dist3(w, keypoints[n].world), 0) / MCPS.length;
    if (!(palmScale >= HAND_QUALITY.MIN_PALM_SCALE_M && palmScale <= HAND_QUALITY.MAX_PALM_SCALE_M)) {
      issues.push("palmScaleOutOfRange");
      geometryOk = false;
    } else {
      const spread = dist3(keypoints.indexMcp.world, keypoints.pinkyMcp.world);
      if (spread < HAND_QUALITY.MIN_PALM_SPREAD_RATIO * palmScale) {
        issues.push("palmCollapsed");
        geometryOk = false;
      }
      const maxSegment = Math.max(...SEGMENTS.map(([a, b]) => dist3(keypoints[a].world, keypoints[b].world)));
      if (maxSegment > HAND_QUALITY.MAX_SEGMENT_TO_PALM_RATIO * palmScale) {
        issues.push("segmentImplausible");
        geometryOk = false;
      }
    }
  }

  return {
    finite,
    palmScale: finite ? palmScale : 0,
    imageSize,
    outsideCount,
    truncated,
    severelyTruncated,
    tooSmall,
    geometryOk,
    valid: geometryOk && !severelyTruncated && !tooSmall,
    issues,
  };
}
