/**
 * HaGRIDHand2DAdapter: one HaGRID record + the box(es) a sample is about → CanonicalHand2DFrame.
 * Class-agnostic: the CALLER (future manifest layer) chooses which boxes a sample represents —
 * the gesture-labelled box of a single-hand sample, one `no_gesture` box of a negative sample, or
 * both boxes of a two-hand sample. Provenance and labels stay in that layer.
 *
 * For every requested box exactly one landmark set must be geometrically associated with it
 * (hagridAssociation.ts), not flagged duplicate, and pass the shared CanonicalHand2D validity rule;
 * otherwise the whole sample is rejected with a reason. Nothing is guessed: index alignment is never
 * assumed, ambiguous / unmatched / duplicate sets are never assigned, and a two-hand request with one
 * usable hand is rejected (never represented as a single hand). Slot order (smaller wrist x first) is
 * applied by preprocessing, identically for runtime frames. Coordinates are copied, never clamped.
 */
import { canonicalHand2D, canonicalHand2DFrame, type CanonicalHand2DFrame, HAND_2D } from "@/perception/canonical/canonicalHand2D";
import { associateHagridLandmarks, type HagridSetAssociation } from "./hagridAssociation";
import { hagridPointsToCanonicalOrder } from "./hagridLandmarks";
import { parseHagridRecord, type HagridRecord } from "./hagridRecord";

export type HagridSampleRequest = {
  /** The record's key in the annotation file (image uuid); becomes the frame's sampleId. */
  imageId: string;
  /** The parsed JSON value of that key (shape not trusted). */
  record: unknown;
  /** Indices into `bboxes` this sample represents: 1 or 2 distinct indices. */
  boxIndices: readonly number[];
};

export type HagridRejectReason =
  | "malformedRecord"
  | "invalidBoxSelection"
  | "malformedBox"
  | "noLandmarkSetForBox"
  | "ambiguousLandmarkSet"
  | "duplicateLandmarkSet"
  | "invalidHandGeometry";

export type HagridAdapterResult =
  | { ok: true; frame: CanonicalHand2DFrame; landmarkSetIndices: number[]; associations: HagridSetAssociation[] }
  | { ok: false; reason: HagridRejectReason; boxIndex: number | null; associations: HagridSetAssociation[] };

/** Box indices carrying exactly `label` (helper for callers; no label vocabulary lives here). */
export function hagridBoxIndicesWithLabel(record: unknown, label: string): number[] {
  const parsed = parseHagridRecord(record);
  return parsed.ok ? parsed.record.labels.flatMap((l, i) => (l === label ? [i] : [])) : [];
}

function setForBox(record: HagridRecord, assoc: HagridSetAssociation[], box: number): { set: number } | { reason: HagridRejectReason } {
  const usable = assoc.filter((a) => (a.kind === "own" || a.kind === "other") && a.boxIndex === box && !a.duplicate);
  if (usable.length === 1) return { set: usable[0].setIndex };
  if (assoc.some((a) => a.boxIndex === box && a.duplicate)) return { reason: "duplicateLandmarkSet" };
  if (assoc.some((a) => a.kind === "ambiguous" && a.candidateBoxes.includes(box))) return { reason: "ambiguousLandmarkSet" };
  return { reason: record.boxes[box] ? "noLandmarkSetForBox" : "malformedBox" };
}

export function adaptHagridSample(req: HagridSampleRequest): HagridAdapterResult {
  const parsed = parseHagridRecord(req.record);
  if (!parsed.ok) return { ok: false, reason: "malformedRecord", boxIndex: null, associations: [] };
  const record = parsed.record;
  const associations = associateHagridLandmarks(record);
  const reject = (reason: HagridRejectReason, boxIndex: number | null = null): HagridAdapterResult => ({ ok: false, reason, boxIndex, associations });

  const boxes = req.boxIndices;
  const inRange = boxes.every((b) => Number.isInteger(b) && b >= 0 && b < record.boxes.length);
  if (boxes.length < 1 || boxes.length > HAND_2D.MAX_HANDS || !inRange || new Set(boxes).size !== boxes.length) {
    return reject("invalidBoxSelection");
  }
  const sets: number[] = [];
  for (const box of boxes) {
    if (!record.boxes[box]) return reject("malformedBox", box);
    const r = setForBox(record, associations, box);
    if ("reason" in r) return reject(r.reason, box);
    sets.push(r.set);
  }
  const hands = sets.map((k) => canonicalHand2D(hagridPointsToCanonicalOrder(record.landmarkSets[k].points!)));
  const bad = hands.findIndex((h) => !h.valid);
  if (bad >= 0) return reject("invalidHandGeometry", boxes[bad]);
  return { ok: true, frame: canonicalHand2DFrame(req.imageId, hands), landmarkSetIndices: sets, associations };
}
