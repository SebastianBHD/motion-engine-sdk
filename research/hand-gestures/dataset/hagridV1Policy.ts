/**
 * Hand Gestures V1 ← HaGRIDv2 dataset policy: which source labels feed which class, which boxes a
 * sample represents, and why a candidate is rejected. Geometry is NOT done here: every hand goes
 * through the production adapter (adaptHagridSample → CanonicalHand2D) and, for features, the
 * production R1 (buildHandGestureStaticFeatures).
 */
import { adaptHagridSample, type HagridAdapterResult, hagridPointsToCanonicalOrder, parseHagridRecord } from "../hagrid";
import { canonicalHand2D, type CanonicalHand2DFrame } from "@/perception/canonical/canonicalHand2D";
import { HAND_GESTURES_V1_CLASSES, type HandGestureClassName } from "@/perception/handGestures/model/contract";

export const HAGRID_SPLITS = ["train", "val", "test"] as const;
export type HagridSplit = (typeof HAGRID_SPLITS)[number];

export const HAGRID_NO_GESTURE = "no_gesture";

/** Contract class → the ONLY HaGRID source class (file / box label) that feeds it. */
export const HAGRID_V1_SOURCE: Readonly<Record<HandGestureClassName, string>> = Object.freeze(
  Object.fromEntries(HAND_GESTURES_V1_CLASSES.map((c) => [c.name, c.name])) as Record<HandGestureClassName, string>,
);
const CLASS_BY_SOURCE = new Map(HAND_GESTURES_V1_CLASSES.map((c) => [HAGRID_V1_SOURCE[c.name], c]));

export type Provenance = "gesture" | "dedicated_no_gesture" | "secondary_no_gesture";
export const PROVENANCE_CODE: Readonly<Record<Provenance, number>> = Object.freeze({ gesture: 0, dedicated_no_gesture: 1, secondary_no_gesture: 2 });

export type SourceRole = "singleHandGesture" | "twoHandGesture" | "dedicatedNoGesture" | "excluded";

export function sourceRole(sourceClass: string): SourceRole {
  const cls = CLASS_BY_SOURCE.get(sourceClass);
  if (!cls) return "excluded";
  if (cls.kind === "background") return "dedicatedNoGesture";
  return cls.kind === "twoHand" ? "twoHandGesture" : "singleHandGesture";
}

/** Detailed rejection reasons (policy + adapter). */
export type RejectReason =
  | "malformedRecord"
  | "missingGestureBox"
  | "multipleGestureBoxes"
  | "unexpectedTwoHandBoxLayout"
  | "malformedBox"
  | "noLandmarks"
  | "malformedLandmarks"
  | "nonFiniteLandmarks"
  | "unmatchedAssociation"
  | "associatedWithOtherBox"
  | "ambiguousAssociation"
  | "duplicateHand"
  | "degenerateGeometry"
  | "noAssociatedLandmarkSet"
  | "invalidBoxSelection";

export type CandidateSpec = { classId: number; className: HandGestureClassName; provenance: Provenance; boxIndices: number[] };

export type EligibleSample = CandidateSpec & {
  handCount: 1 | 2;
  landmarkSetIndices: number[];
  frame: CanonicalHand2DFrame;
};

export type RejectedSample = CandidateSpec & {
  reason: RejectReason;
  /** Two-hand sample that did not yield two valid, distinct hands (reason = the first failing box's cause). */
  twoHandIncomplete: boolean;
};

export type RecordOutcome = {
  /** Samples this record could contribute (before user filters); empty for excluded sources. */
  candidates: CandidateSpec[];
  eligible: EligibleSample[];
  rejected: RejectedSample[];
  /** Boxes whose label is neither the file's class nor no_gesture (never used, never relabelled). */
  foreignBoxes: number;
  /** The record itself failed the format check (no candidate can be derived). */
  malformed: boolean;
};

const classOf = (name: HandGestureClassName) => HAND_GESTURES_V1_CLASSES.find((c) => c.name === name)!;
const spec = (name: HandGestureClassName, provenance: Provenance, boxIndices: number[]): CandidateSpec => ({
  classId: classOf(name).id,
  className: name,
  provenance,
  boxIndices,
});

/** Candidate samples of a record from labels alone (no geometry). `null` = record is malformed. */
export function candidateSpecs(sourceClass: string, record: unknown): { specs: CandidateSpec[]; policyRejects: { spec: CandidateSpec; reason: RejectReason }[]; foreignBoxes: number } | null {
  const role = sourceRole(sourceClass);
  if (role === "excluded") return { specs: [], policyRejects: [], foreignBoxes: 0 };
  const parsed = parseHagridRecord(record);
  if (!parsed.ok) return null;
  const labels = parsed.record.labels;
  const ng = labels.flatMap((l, i) => (l === HAGRID_NO_GESTURE ? [i] : []));
  const foreignBoxes = labels.filter((l) => l !== sourceClass && l !== HAGRID_NO_GESTURE).length;
  const specs: CandidateSpec[] = [];
  const policyRejects: { spec: CandidateSpec; reason: RejectReason }[] = [];
  const cls = CLASS_BY_SOURCE.get(sourceClass)!;
  if (role === "dedicatedNoGesture") {
    for (const b of ng) specs.push(spec("no_gesture", "dedicated_no_gesture", [b]));
    return { specs, policyRejects, foreignBoxes };
  }
  const gestureBoxes = labels.flatMap((l, i) => (l === sourceClass ? [i] : []));
  const gesture = spec(cls.name, "gesture", gestureBoxes);
  specs.push(gesture);
  if (role === "singleHandGesture") {
    if (gestureBoxes.length === 0) policyRejects.push({ spec: gesture, reason: "missingGestureBox" });
    else if (gestureBoxes.length > 1) policyRejects.push({ spec: gesture, reason: "multipleGestureBoxes" });
    for (const b of ng) specs.push(spec("no_gesture", "secondary_no_gesture", [b]));
  } else if (gestureBoxes.length !== 2 || labels.length !== 2) {
    policyRejects.push({ spec: gesture, reason: "unexpectedTwoHandBoxLayout" });
  }
  return { specs, policyRejects, foreignBoxes };
}

/** Maps an adapter rejection to a detailed reason (index alignment is used ONLY to explain, never to assign). */
export function rejectReason(result: Extract<HagridAdapterResult, { ok: false }>, record: unknown): RejectReason {
  switch (result.reason) {
    case "malformedRecord":
    case "malformedBox":
    case "invalidBoxSelection":
      return result.reason;
    case "ambiguousLandmarkSet":
      return "ambiguousAssociation";
    case "duplicateLandmarkSet":
      return "duplicateHand";
    case "invalidHandGeometry": {
      const parsed = parseHagridRecord(record);
      const assoc = result.associations.find((a) => a.boxIndex === result.boxIndex && !a.duplicate);
      const pts = parsed.ok && assoc ? parsed.record.landmarkSets[assoc.setIndex].points : null;
      const why = pts ? canonicalHand2D(hagridPointsToCanonicalOrder(pts)).invalidReason : null;
      return why === "nonFinite" ? "nonFiniteLandmarks" : "degenerateGeometry";
    }
    case "noLandmarkSetForBox": {
      const parsed = parseHagridRecord(record);
      const box = result.boxIndex ?? -1;
      const aligned = parsed.ok ? parsed.record.landmarkSets[box] : undefined;
      if (!aligned) return "noAssociatedLandmarkSet";
      if (aligned.status === "empty") return "noLandmarks";
      if (aligned.status === "nonFinite" || aligned.status === "nonNumeric") return "nonFiniteLandmarks";
      if (aligned.status !== "ok") return "malformedLandmarks";
      const kind = result.associations[box]?.kind;
      if (kind === "unmatched") return "unmatchedAssociation";
      if (kind === "ambiguous") return "ambiguousAssociation";
      if (kind === "own" || kind === "other") return "associatedWithOtherBox";
      return "noAssociatedLandmarkSet";
    }
  }
}

/** All candidate samples of one (already user-filtered) record, adapted through the production adapter. */
export function processRecord(sourceClass: string, imageId: string, record: unknown): RecordOutcome {
  const c = candidateSpecs(sourceClass, record);
  if (c === null) return { candidates: [], eligible: [], rejected: [], foreignBoxes: 0, malformed: true };
  const out: RecordOutcome = { candidates: c.specs, eligible: [], rejected: [], foreignBoxes: c.foreignBoxes, malformed: false };
  const policy = new Map(c.policyRejects.map((r) => [r.spec, r.reason]));
  for (const s of c.specs) {
    const twoHand = s.provenance === "gesture" && sourceRole(sourceClass) === "twoHandGesture";
    const pre = policy.get(s);
    if (pre) {
      out.rejected.push({ ...s, reason: pre, twoHandIncomplete: twoHand });
      continue;
    }
    const r = adaptHagridSample({ imageId, record, boxIndices: s.boxIndices });
    if (!r.ok) {
      out.rejected.push({ ...s, reason: rejectReason(r, record), twoHandIncomplete: twoHand });
      continue;
    }
    out.eligible.push({ ...s, handCount: r.frame.hands.length as 1 | 2, landmarkSetIndices: r.landmarkSetIndices, frame: r.frame });
  }
  return out;
}

/** Candidate count of a record without geometry (used to account for user-filtered records). */
export function candidateCount(sourceClass: string, record: unknown): { byClass: Map<string, number>; malformed: boolean } {
  const c = candidateSpecs(sourceClass, record);
  const byClass = new Map<string, number>();
  if (!c) return { byClass, malformed: true };
  for (const s of c.specs) byClass.set(s.className, (byClass.get(s.className) ?? 0) + 1);
  return { byClass, malformed: false };
}
