/**
 * Geometric landmark-set ↔ box association for HaGRID (the arrays are NOT index-aligned: in the
 * full audit 96.0 % of landmark sets sit in their own box, 0.72 % in the other box, 2.76 % are
 * ambiguous, 0.55 % in no box). Same rules and constants as the audited reference implementation
 * (research/hand-gestures/training/hagrid_annotations.py), so audit counts describe what this adapter accepts.
 *
 *  contained(set, box)  = fraction of the 21 points inside the box grown by BOX_MARGIN·size per side
 *  candidate boxes      = boxes with contained ≥ MIN_CONTAINMENT
 *  none                 → "unmatched"
 *  ≥ 2 candidates: best = max contained, then max IoU(landmark extent, box), then lower index; it
 *    must win by ≥ MIN_CONTAINMENT_MARGIN containment, or (runner-up also a candidate) by
 *    ≥ MIN_IOU_MARGIN IoU — otherwise "ambiguous"
 *  "own" (best = same index) / "other" (best = another index)
 *  two sets claiming one box → both "ambiguous"
 *  two sets with mean point distance < DUPLICATE_MEAN_DIST_RATIO × the larger palm scale → both
 *    flagged duplicate (the same hand landmarked twice); a duplicate is never used.
 */
import type { Vec2 } from "@/math/types";
import { hand2DPalmScale } from "@/perception/canonical/canonicalHand2D";
import { hagridPointsToCanonicalOrder } from "./hagridLandmarks";
import type { HagridBox, HagridRecord } from "./hagridRecord";

export const HAGRID_ASSOCIATION = Object.freeze({
  BOX_MARGIN: 0.05,
  MIN_CONTAINMENT: 0.8,
  MIN_CONTAINMENT_MARGIN: 0.25,
  MIN_IOU_MARGIN: 0.1,
  DUPLICATE_MEAN_DIST_RATIO: 0.1,
});

export type HagridAssociationKind = "own" | "other" | "ambiguous" | "unmatched" | "noLandmarks";

export type HagridSetAssociation = {
  setIndex: number;
  kind: HagridAssociationKind;
  /** The associated box (own / other only). */
  boxIndex: number | null;
  /** Boxes containing ≥ MIN_CONTAINMENT of the points (diagnostics; explains "ambiguous"). */
  candidateBoxes: number[];
  duplicate: boolean;
};

export function containment(points: readonly Vec2[], b: HagridBox, margin = HAGRID_ASSOCIATION.BOX_MARGIN): number {
  const x0 = b.x - margin * b.w;
  const x1 = b.x + b.w + margin * b.w;
  const y0 = b.y - margin * b.h;
  const y1 = b.y + b.h + margin * b.h;
  const inside = points.filter((p) => p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1).length;
  return inside / points.length;
}

export function landmarkExtent(points: readonly Vec2[]): HagridBox {
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const x = Math.min(...xs);
  const y = Math.min(...ys);
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

export function iou(a: HagridBox, b: HagridBox): number {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = ix * iy;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

export function associateHagridLandmarks(record: HagridRecord): HagridSetAssociation[] {
  const C = HAGRID_ASSOCIATION;
  const out: HagridSetAssociation[] = record.landmarkSets.map((s) => ({
    setIndex: s.index,
    kind: s.points ? "unmatched" : "noLandmarks",
    boxIndex: null,
    candidateBoxes: [],
    duplicate: false,
  }));
  const claims = new Map<number, number[]>();
  record.landmarkSets.forEach((set, k) => {
    if (!set.points) return;
    const pts = set.points;
    const fits = record.boxes.map((b) => (b ? containment(pts, b) : 0));
    out[k].candidateBoxes = fits.flatMap((f, i) => (f >= C.MIN_CONTAINMENT ? [i] : []));
    if (fits.length === 0 || Math.max(...fits) < C.MIN_CONTAINMENT) return; // unmatched
    const extent = landmarkExtent(pts);
    const ious = record.boxes.map((b) => (b ? iou(extent, b) : 0));
    const order = fits.map((_, i) => i).sort((i, j) => fits[j] - fits[i] || ious[j] - ious[i] || i - j);
    const best = order[0];
    if (order.length > 1) {
      const second = order[1];
      const clear =
        fits[best] - fits[second] >= C.MIN_CONTAINMENT_MARGIN ||
        (fits[second] >= C.MIN_CONTAINMENT && ious[best] - ious[second] >= C.MIN_IOU_MARGIN);
      if (!clear) {
        out[k].kind = "ambiguous";
        return;
      }
    }
    out[k].kind = best === set.index ? "own" : "other";
    out[k].boxIndex = best;
    claims.set(best, [...(claims.get(best) ?? []), k]);
  });
  for (const ks of claims.values()) {
    if (ks.length < 2) continue;
    for (const k of ks) {
      out[k].kind = "ambiguous";
      out[k].boxIndex = null;
    }
  }
  markDuplicates(record, out);
  return out;
}

function markDuplicates(record: HagridRecord, out: HagridSetAssociation[]) {
  const withPts = record.landmarkSets.map((s, k) => ({ s, k })).filter(({ s }) => s.points !== null);
  for (let i = 0; i < withPts.length; i++) {
    for (let j = i + 1; j < withPts.length; j++) {
      const a = withPts[i].s.points!;
      const b = withPts[j].s.points!;
      const scale = Math.max(hand2DPalmScale(hagridPointsToCanonicalOrder(a)), hand2DPalmScale(hagridPointsToCanonicalOrder(b)), 1e-9);
      let sum = 0;
      for (let p = 0; p < a.length; p++) sum += Math.sqrt((a[p].x - b[p].x) ** 2 + (a[p].y - b[p].y) ** 2);
      if (sum / a.length / scale < HAGRID_ASSOCIATION.DUPLICATE_MEAN_DIST_RATIO) {
        out[withPts[i].k].duplicate = true;
        out[withPts[j].k].duplicate = true;
      }
    }
  }
}
