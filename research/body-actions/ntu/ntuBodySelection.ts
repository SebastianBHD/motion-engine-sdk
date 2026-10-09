/**
 * NTU performer selection: ONE Kinect body track per recording, chosen at the SEQUENCE
 * level (never per frame), action-agnostic, conservative. Evidence and numbers:
 * research/body-actions/docs/ntu-adapter-v1.md §7 (derived from every track of NTU RGB+D 60).
 *
 *  1. Tracks = records grouped by Kinect bodyId (ntuBodyTracks.ts).
 *  2. Candidate ("plausible") ⇔ ≥ MIN_TRACKED_RECORDS tracked records ∧ median height ≥
 *     MIN_HEIGHT_M ∧ median width/height ≤ MAX_ASPECT. Loose bounds that only reject
 *     obvious non-persons (Kinect ghosts are small and wide).
 *  3. 0 candidates → noPlausibleBody. 1 candidate → selected.
 *  4. ≥ 2 candidates that never overlap in time → ambiguous(sequentialIdentities): they may
 *     be one person re-identified, or two people; V1 does not stitch identities.
 *  5. ≥ 2 overlapping candidates → selected only if EXACTLY ONE is "person-like"
 *     (median height ≥ PERSON_LIKE_MIN_HEIGHT_M ∧ aspect ≤ PERSON_LIKE_MAX_ASPECT ≈ the
 *     1st/99th percentile of lone performers); otherwise ambiguous — no forced choice.
 *
 * Deliberately NOT used: amount of motion (ghosts jitter, so "most motion" picks them),
 * track length alone (ghosts often persist through the whole recording), action labels.
 */
import { buildNtuBodyTracks, ntuTrackFeatures, type NtuTrackFeatures } from "./ntuBodyTracks";
import type { NtuSequence } from "./ntuTypes";

export const NTU_BODY_SELECTION = {
  MIN_TRACKED_RECORDS: 5,
  MIN_HEIGHT_M: 0.4,
  MAX_ASPECT: 1.5,
  PERSON_LIKE_MIN_HEIGHT_M: 0.7,
  PERSON_LIKE_MAX_ASPECT: 0.9,
} as const;

export type NtuSelectionStatus = "selected" | "noBody" | "noPlausibleBody" | "ambiguous";
export type NtuAmbiguityReason = "multiplePersonLikeBodies" | "noPersonLikeBody" | "sequentialIdentities";
export type NtuSelectionBasis = "onlyCandidate" | "onlyPersonLike";
export type NtuCandidateRejection = "tooFewTrackedRecords" | "tooShort" | "tooWide";

export type NtuCandidate = {
  features: NtuTrackFeatures;
  /** Empty ⇔ plausible. */
  rejectedBecause: NtuCandidateRejection[];
  personLike: boolean;
};

export type NtuPerformerSelection = {
  status: NtuSelectionStatus;
  /** Selected Kinect bodyId (status "selected" only). */
  bodyId: string | null;
  basis: NtuSelectionBasis | null;
  ambiguity: NtuAmbiguityReason | null;
  /** Every body track of the recording, in first-appearance order, with its verdict. */
  candidates: NtuCandidate[];
};

const S = NTU_BODY_SELECTION;

function judge(features: NtuTrackFeatures): NtuCandidate {
  const aspect = features.width / features.height;
  const rejectedBecause: NtuCandidateRejection[] = [];
  if (!(features.trackedRecords >= S.MIN_TRACKED_RECORDS)) rejectedBecause.push("tooFewTrackedRecords");
  if (!(features.height >= S.MIN_HEIGHT_M)) rejectedBecause.push("tooShort"); // NaN fails too
  if (!(aspect <= S.MAX_ASPECT)) rejectedBecause.push("tooWide");
  const personLike = features.height >= S.PERSON_LIKE_MIN_HEIGHT_M && aspect <= S.PERSON_LIKE_MAX_ASPECT;
  return { features, rejectedBecause, personLike };
}

const overlaps = (a: NtuTrackFeatures, b: NtuTrackFeatures) => a.firstFrame <= b.lastFrame && b.firstFrame <= a.lastFrame;

export function selectNtuPerformer(seq: NtuSequence): NtuPerformerSelection {
  const candidates = buildNtuBodyTracks(seq).map((t) => judge(ntuTrackFeatures(t)));
  const result = (
    status: NtuSelectionStatus,
    pick: NtuCandidate | null = null,
    basis: NtuSelectionBasis | null = null,
    ambiguity: NtuAmbiguityReason | null = null,
  ): NtuPerformerSelection => ({ status, bodyId: pick ? pick.features.bodyId : null, basis, ambiguity, candidates });

  if (!candidates.length) return result("noBody");
  const plausible = candidates.filter((c) => c.rejectedBecause.length === 0);
  if (!plausible.length) return result("noPlausibleBody");
  if (plausible.length === 1) return result("selected", plausible[0], "onlyCandidate");

  const anyOverlap = plausible.some((a, i) => plausible.slice(i + 1).some((b) => overlaps(a.features, b.features)));
  if (!anyOverlap) return result("ambiguous", null, null, "sequentialIdentities");
  const personLike = plausible.filter((c) => c.personLike);
  if (personLike.length === 1) return result("selected", personLike[0], "onlyPersonLike");
  return result("ambiguous", null, null, personLike.length ? "multiplePersonLikeBodies" : "noPersonLikeBody");
}
