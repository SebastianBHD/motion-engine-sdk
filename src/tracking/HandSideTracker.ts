/**
 * Temporally stable anatomical LEFT/RIGHT assignment for detected hands.
 *
 * Tracker-agnostic and deterministic (state depends only on the input
 * sequence). Each frame:
 *
 *  0. BODY GATE: body evidence is used only if the detected body is globally
 *     plausible (see assessBodyPlausibility) — pose models hallucinate a full,
 *     high-visibility body inside a close-up hand.
 *     DEDUPLICATION: detector duplicates are removed only when image layout AND
 *     3D shape are near-identical (see handAssignment.ts), so two real hands
 *     touching survive.
 *  1. MATCH detections to existing tracks by image wrist distance (joint 2×2
 *     search, gated by distance and track timeout; a small penalty when the
 *     detection's evidence prefers the other side breaks ties at contact).
 *  2. EVIDENCE per detection and side S:
 *       E(S) = w_body·bodyCost(S) + w_cls·classifierCost(S)       (lower = better)
 *     bodyCost  — proximity of the body model's hand points (wrist + coarse
 *                 knuckles) to the hand's palm points, relative to the hand's
 *                 image size (whole-body context, strongest cue): relative
 *                 distance when both body hands are visible; with only one,
 *                 near it ⇒ that side, far from it ⇒ the other side
 *     classifierCost — the provider's handedness label, weighted by its score
 *     With no evidence at all, the image side of the UNMIRRORED frame is used
 *     (subject's left appears on the image right).
 *  3. HYSTERESIS for matched tracks: the track keeps its side unless the
 *     evidence prefers the other side by ≥ SWITCH_MARGIN for SWITCH_FRAMES
 *     consecutive frames.
 *  4. JOINT RESOLUTION: two hands never share a side; on conflict the
 *     assignment with the lower total cost (evidence + cost of breaking a
 *     track) wins, the loser is marked `conflict`.
 *
 * Works entirely in unmirrored image space: presentation mirroring can never
 * affect the result.
 */
import type { Vec2 } from "@/math/types";
import { dropDuplicateHands, type HandCandidate } from "./handAssignment";
import { BODY_PLAUSIBILITY, HAND_SIDE_TRACKING } from "./trackingThresholds";
import type { BodyKeypointName, HandKeypointName } from "./types/keypoints";
import type {
  BodyPlausibility,
  HandAssignmentDiagnostics,
  HandSide,
  HandSideMethod,
  RawBody,
  RawHand,
} from "./types/RawTrackingFrame";

/**
 * Bump when the side-assignment rules change. Shown in the tracking inspector
 * so a stale page (dev hot reload keeps the tracker instance created at page
 * load) is visible: reload the page if it does not match.
 */
export const HAND_SIDE_LOGIC_VERSION = 4;

export { HAND_SIDE_TRACKING };

type Track = {
  id: number;
  side: HandSide;
  wrist: Vec2;
  lastSeen: number;
  ageFrames: number;
  contradictions: number;
};

type Evidence = { cost: Record<HandSide, number>; method: Exclude<HandSideMethod, "track" | "conflict"> };

const OTHER: Record<HandSide, HandSide> = { left: "right", right: "left" };
const round3 = (v: number) => Math.round(v * 1000) / 1000;

const BODY_HAND_POINTS: Record<HandSide, BodyKeypointName[]> = {
  left: ["leftWrist", "leftIndexKnuckle", "leftPinkyKnuckle", "leftThumbKnuckle"],
  right: ["rightWrist", "rightIndexKnuckle", "rightPinkyKnuckle", "rightThumbKnuckle"],
};
const PALM_POINTS: HandKeypointName[] = ["wrist", "thumbCmc", "indexMcp", "middleMcp", "ringMcp", "pinkyMcp"];

const inBox = (p: Vec2, c: HandCandidate) => {
  const pts = Object.values(c.keypoints).map((k) => k.image);
  const xs = pts.map((q) => q.x);
  const ys = pts.map((q) => q.y);
  return p.x >= Math.min(...xs) && p.x <= Math.max(...xs) && p.y >= Math.min(...ys) && p.y <= Math.max(...ys);
};

/**
 * Is the detected body trustworthy enough to act as hand-side evidence?
 * Checks are global (whole-body scale and layout vs the detected hands),
 * never individual wrist/knuckle visibilities, and never gesture-specific.
 */
export function assessBodyPlausibility(
  body: RawBody | null,
  hands: HandCandidate[],
  image: { width: number; height: number },
): BodyPlausibility {
  const P = BODY_PLAUSIBILITY;
  if (!body) return { plausible: false, reason: "noBody", shoulderWidth: null };
  const ls = body.keypoints.leftShoulder;
  const rs = body.keypoints.rightShoulder;
  if (!(ls.confidence >= P.SHOULDER_VISIBILITY && rs.confidence >= P.SHOULDER_VISIBILITY)) {
    return { plausible: false, reason: "shouldersNotVisible", shoulderWidth: null };
  }
  const aspect = image.width > 0 && image.height > 0 ? image.width / image.height : 1;
  const shoulderWidth = Math.hypot((ls.image.x - rs.image.x) * aspect, ls.image.y - rs.image.y);
  if (!(shoulderWidth >= P.MIN_SHOULDER_WIDTH)) return { plausible: false, reason: "bodyTooSmall", shoulderWidth };
  for (const h of hands) {
    if (inBox(ls.image, h) && inBox(rs.image, h)) return { plausible: false, reason: "shouldersInsideHand", shoulderWidth };
    if (h.quality.imageSize > P.MAX_HAND_TO_SHOULDER_RATIO * shoulderWidth) {
      return { plausible: false, reason: "handTooLargeForBody", shoulderWidth };
    }
  }
  return { plausible: true, reason: "ok", shoulderWidth };
}

export class HandSideTracker {
  /** Version of the rules THIS instance runs (captured at construction). */
  readonly logicVersion = HAND_SIDE_LOGIC_VERSION;
  private tracks: Track[] = [];
  private nextId = 1;
  /** Diagnostics of the most recent assign() call. */
  lastDiagnostics: HandAssignmentDiagnostics = {
    detections: 0,
    duplicatesRemoved: 0,
    overlappingKept: 0,
    body: { plausible: false, reason: "noBody", shoulderWidth: null },
  };

  reset(): void {
    this.tracks = [];
  }

  /** De-duplicates candidates and assigns sides. Returns at most one hand per side. */
  assign(
    candidates: HandCandidate[],
    body: RawBody | null,
    timestamp: number,
    image: { width: number; height: number },
  ): RawHand[] {
    const C = HAND_SIDE_TRACKING;
    const aspect = image.width > 0 && image.height > 0 ? image.width / image.height : 1;
    const dist = (a: Vec2, b: Vec2) => Math.hypot((a.x - b.x) * aspect, a.y - b.y);

    this.tracks = this.tracks.filter((t) => timestamp - t.lastSeen <= C.TRACK_TIMEOUT_MS);

    // 0. Body gate + de-duplication.
    const plausibility = assessBodyPlausibility(body, candidates, image);
    const trustedBody = plausibility.plausible ? body : null;
    const recentTwoHands = (a: HandCandidate, b: HandCandidate) => {
      const near = (c: HandCandidate) => this.tracks.filter((t) => dist(c.keypoints.wrist.image, t.wrist) <= C.MAX_MATCH_DISTANCE);
      const sides = new Set([...near(a), ...near(b)].map((t) => t.side));
      return sides.size === 2;
    };
    const dedup = dropDuplicateHands(candidates, image, recentTwoHands);
    this.lastDiagnostics = {
      detections: candidates.length,
      duplicatesRemoved: dedup.duplicatesRemoved,
      overlappingKept: dedup.overlappingKept,
      body: plausibility,
    };
    const hands = dedup.kept.slice(0, 2);
    if (hands.length === 0) return [];

    // 1. Evidence, then match detections to tracks (exhaustive for ≤ 2 × ≤ 2).
    const evidence = hands.map((c) => this.evidence(c, trustedBody, dist));
    const preferred = evidence.map((e): HandSide => (e.cost.left <= e.cost.right ? "left" : "right"));
    const match = this.matchTracks(hands, (c, t) => {
      const i = hands.indexOf(c);
      return dist(c.keypoints.wrist.image, t.wrist) + (preferred[i] !== t.side ? C.MATCH_SIDE_PENALTY : 0);
    });

    // 3. Per-hand desired side with hysteresis.
    const desired: Array<{ side: HandSide; method: HandSideMethod; switched: boolean }> = hands.map((_, i) => {
      const e = evidence[i];
      const best: HandSide = e.cost.left <= e.cost.right ? "left" : "right";
      const track = match[i];
      if (!track) return { side: best, method: e.method, switched: false };
      const contradicts = best !== track.side && e.cost[track.side] - e.cost[best] >= C.SWITCH_MARGIN;
      track.contradictions = contradicts ? track.contradictions + 1 : 0;
      if (track.contradictions >= C.SWITCH_FRAMES) {
        track.contradictions = 0;
        return { side: best, method: e.method, switched: true };
      }
      return { side: track.side, method: "track", switched: false };
    });

    // 4. Joint conflict resolution: two hands must not share a side.
    if (hands.length === 2 && desired[0].side === desired[1].side) {
      const cost = (i: number, side: HandSide) =>
        evidence[i].cost[side] + (match[i] && match[i]!.side !== side ? C.TRACK_BREAK_COST : 0);
      const keepFirst = cost(0, desired[0].side) + cost(1, OTHER[desired[0].side]);
      const keepSecond = cost(0, OTHER[desired[1].side]) + cost(1, desired[1].side);
      const loser = keepFirst <= keepSecond ? 1 : 0;
      const loserSide = OTHER[desired[loser].side];
      desired[loser] = {
        side: loserSide,
        method: "conflict",
        switched: !!match[loser] && match[loser]!.side !== loserSide,
      };
    }

    // 5. Update / create tracks and emit.
    const out: RawHand[] = hands.map((c, i) => {
      let track = match[i];
      if (!track) {
        track = { id: this.nextId++, side: desired[i].side, wrist: c.keypoints.wrist.image, lastSeen: timestamp, ageFrames: 0, contradictions: 0 };
        this.tracks.push(track);
      }
      track.side = desired[i].side;
      track.wrist = { ...c.keypoints.wrist.image };
      track.lastSeen = timestamp;
      track.ageFrames++;
      return {
        ...c,
        side: desired[i].side,
        track: {
          trackId: track.id,
          sideMethod: desired[i].method,
          trackAgeFrames: track.ageFrames,
          sideSwitched: desired[i].switched,
          sideCost: { left: round3(evidence[i].cost.left), right: round3(evidence[i].cost.right) },
        },
      };
    });
    // Tracks sharing a side after resolution cannot happen, but keep the invariant explicit.
    return out.filter((h, i) => out.findIndex((o) => o.side === h.side) === i);
  }

  private evidence(c: HandCandidate, body: RawBody | null, dist: (a: Vec2, b: Vec2) => number): Evidence {
    const C = HAND_SIDE_TRACKING;
    const cost: Record<HandSide, number> = { left: 0, right: 0 };
    let method: Evidence["method"] = "imagePosition";
    let hasEvidence = false;

    // Body evidence compares the body model's hand points (wrist + coarse
    // knuckles) with the hand model's PALM points, normalized by the hand's own
    // image size: the two models place "the wrist" differently, and a hand close
    // to the camera can span half the image.
    const dL = this.bodyDistance(c, body, "left", dist);
    const dR = this.bodyDistance(c, body, "right", dist);
    const radius = Math.max(C.MIN_BODY_RADIUS, C.BODY_RADIUS_HAND_FACTOR * c.quality.imageSize);
    if (dL !== null && dR !== null) {
      // Both body hands visible: relative proximity.
      const total = dL + dR;
      if (total > 1e-6) {
        cost.left += C.BODY_WEIGHT * (dL / total);
        cost.right += C.BODY_WEIGHT * (dR / total);
      } else {
        cost.left += C.BODY_WEIGHT * 0.5;
        cost.right += C.BODY_WEIGHT * 0.5;
      }
      method = "body";
      hasEvidence = true;
    } else if (dL !== null || dR !== null) {
      // Only one body hand visible (the other arm lowered / out of frame — very
      // common at a desk): a hand AT it is that side; far from it, the other side.
      const side: HandSide = dL !== null ? "left" : "right";
      const near = Math.min(1, (dL ?? dR)! / radius);
      cost[side] += C.BODY_WEIGHT * near;
      cost[OTHER[side]] += C.BODY_WEIGHT * (1 - near);
      method = "body";
      hasEvidence = true;
    }

    const { classifierSide, classifierScore } = c.detection;
    if (classifierSide && classifierScore !== null && Number.isFinite(classifierScore)) {
      const p = Math.min(1, Math.max(0, classifierScore));
      // The per-crop classifier is often wrong on unusual poses (e.g. a thumb
      // up seen from the side); whole-body evidence outranks it.
      const wc = hasEvidence ? C.CLASSIFIER_WEIGHT_WITH_BODY : C.CLASSIFIER_WEIGHT;
      cost[classifierSide] += wc * (1 - p);
      cost[OTHER[classifierSide]] += wc * p;
      if (!hasEvidence) method = "classifier";
      hasEvidence = true;
    }

    if (!hasEvidence) {
      // Unmirrored image: the subject's LEFT hand appears on the image RIGHT.
      const x = c.keypoints.wrist.image.x;
      cost.left = x >= 0.5 ? 0 : 1;
      cost.right = x >= 0.5 ? 1 : 0;
    }
    return { cost, method };
  }

  /**
   * Smallest image distance between the body model's reliable hand points of
   * `side` (wrist, index/pinky/thumb knuckles) and the candidate's palm points.
   * null = that side has no reliable body hand point.
   */
  private bodyDistance(
    c: HandCandidate,
    body: RawBody | null,
    side: HandSide,
    dist: (a: Vec2, b: Vec2) => number,
  ): number | null {
    if (!body) return null;
    const names = BODY_HAND_POINTS[side];
    const pts = names
      .map((n) => body.keypoints[n])
      .filter((k) => k.confidence >= HAND_SIDE_TRACKING.RELIABLE_BODY_WRIST_VISIBILITY)
      .map((k) => k.image);
    if (pts.length === 0) return null;
    let best = Infinity;
    for (const p of pts) for (const n of PALM_POINTS) best = Math.min(best, dist(p, c.keypoints[n].image));
    return Number.isFinite(best) ? best : null;
  }

  /** Assignment of candidates to live tracks maximizing matches, then minimizing total distance. */
  private matchTracks(hands: HandCandidate[], d: (c: HandCandidate, t: Track) => number): Array<Track | null> {
    const gate = HAND_SIDE_TRACKING.MAX_MATCH_DISTANCE;
    const options = (i: number): Array<Track | null> => [
      null,
      ...this.tracks.filter((t) => d(hands[i], t) <= gate),
    ];
    let best: Array<Track | null> = hands.map(() => null);
    let bestMatches = 0;
    let bestCost = 0;
    const consider = (assignment: Array<Track | null>) => {
      const used = assignment.filter((t): t is Track => !!t);
      if (new Set(used).size !== used.length) return;
      const matches = used.length;
      const cost = assignment.reduce((acc, t, i) => acc + (t ? d(hands[i], t) : 0), 0);
      if (matches > bestMatches || (matches === bestMatches && cost < bestCost)) {
        best = assignment;
        bestMatches = matches;
        bestCost = cost;
      }
    };
    if (hands.length === 1) for (const t of options(0)) consider([t]);
    else for (const a of options(0)) for (const b of options(1)) consider([a, b]);
    return best;
  }
}
