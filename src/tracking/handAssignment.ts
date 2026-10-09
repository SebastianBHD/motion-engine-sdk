import type { Vec2, Vec3 } from "@/math/types";
import { HAND_KEYPOINT_NAMES } from "./types/keypoints";
import type { RawHand } from "./types/RawTrackingFrame";
import { HAND_DUPLICATES } from "./trackingThresholds";

/** A detected hand before its anatomical side and track are resolved. */
export type HandCandidate = Omit<RawHand, "side" | "track">;

export type DuplicateComparison = {
  /** Mean per-landmark image distance / larger hand image size. */
  imageMeanRatio: number;
  /** Mean per-landmark wrist-relative world distance / larger palm scale. */
  worldMeanRatio: number;
  /** Layout near-identical in the image (overlapping hands OR a duplicate). */
  imageIdentical: boolean;
  /** Same physical hand: image AND 3D shape near-identical. */
  duplicate: boolean;
};

const sub3 = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });

/**
 * Compares two detections with ALL 21 landmarks. Two real hands touching
 * (clapping, palms together) can overlap in the image, but they are mirror
 * images of each other, so their wrist-relative 3D shapes differ; a detector
 * duplicate of one hand matches in both — except flat palms pressed together,
 * which are nearly mirror-symmetric; `dropDuplicateHands` therefore also uses
 * labels and temporal evidence before removing anything.
 */
export function compareDetections(
  a: HandCandidate,
  b: HandCandidate,
  image: { width: number; height: number },
): DuplicateComparison {
  const aspect = image.width > 0 && image.height > 0 ? image.width / image.height : 1;
  const d2 = (p: Vec2, q: Vec2) => Math.hypot((p.x - q.x) * aspect, p.y - q.y);
  let img = 0;
  let world = 0;
  const wa = a.keypoints.wrist.world;
  const wb = b.keypoints.wrist.world;
  for (const n of HAND_KEYPOINT_NAMES) {
    img += d2(a.keypoints[n].image, b.keypoints[n].image);
    const ra = sub3(a.keypoints[n].world, wa);
    const rb = sub3(b.keypoints[n].world, wb);
    world += Math.hypot(ra.x - rb.x, ra.y - rb.y, ra.z - rb.z);
  }
  const n = HAND_KEYPOINT_NAMES.length;
  const imageMeanRatio = img / n / Math.max(a.quality.imageSize, b.quality.imageSize, 1e-6);
  const worldMeanRatio = world / n / Math.max(a.quality.palmScale, b.quality.palmScale, 1e-6);
  const imageIdentical = imageMeanRatio < HAND_DUPLICATES.MAX_IMAGE_MEAN_RATIO;
  return {
    imageMeanRatio,
    worldMeanRatio,
    imageIdentical,
    duplicate: imageIdentical && worldMeanRatio < HAND_DUPLICATES.MAX_WORLD_MEAN_RATIO,
  };
}

export type DeduplicationResult = {
  kept: HandCandidate[];
  duplicatesRemoved: number;
  /** Pairs overlapping in the image but kept as two hands (e.g. palms together). */
  overlappingKept: number;
};

/** Both detections confidently labelled as opposite hands by the provider. */
export function confidentlyOppositeLabels(a: HandCandidate, b: HandCandidate): boolean {
  const A = a.detection;
  const B = b.detection;
  return (
    !!A.classifierSide &&
    !!B.classifierSide &&
    A.classifierSide !== B.classifierSide &&
    (A.classifierScore ?? 0) >= HAND_DUPLICATES.OPPOSITE_LABEL_MIN_SCORE &&
    (B.classifierScore ?? 0) >= HAND_DUPLICATES.OPPOSITE_LABEL_MIN_SCORE
  );
}

/**
 * Removes detector duplicates (keeps provider order: the first of a duplicate
 * pair survives). A geometric duplicate is still kept as a second hand when
 * the provider confidently labels the two as opposite hands, or when the
 * caller reports (`twoHandsRecentlyHere`) that two tracks of different sides
 * were just observed at that spot.
 */
export function dropDuplicateHands(
  candidates: HandCandidate[],
  image: { width: number; height: number } = { width: 0, height: 0 },
  twoHandsRecentlyHere: (a: HandCandidate, b: HandCandidate) => boolean = () => false,
): DeduplicationResult {
  const kept: HandCandidate[] = [];
  let duplicatesRemoved = 0;
  let overlappingKept = 0;
  for (const c of candidates) {
    let isDuplicate = false;
    for (const k of kept) {
      const cmp = compareDetections(k, c, image);
      if (cmp.duplicate && !confidentlyOppositeLabels(k, c) && !twoHandsRecentlyHere(k, c)) {
        isDuplicate = true;
        break;
      }
      if (cmp.imageIdentical) overlappingKept++;
    }
    if (isDuplicate) duplicatesRemoved++;
    else kept.push(c);
  }
  return { kept, duplicatesRemoved, overlappingKept };
}
