/**
 * Body Readiness Gate — an APPLICATION decision taken before Body Actions V1 inference:
 * "is enough of the body visible to trust a model trained on complete skeletons?"
 *
 * It reads canonical validity (CanonicalBody V1 joints + translation, as produced by the existing runtime adapter)
 * and never changes canonical frames, masks, interpolation, preprocessing or tensors. If not ready, the runtime
 * simply does not submit the window.
 *
 * Two layers:
 *  1. Frame-level readiness with hysteresis on OBSERVATION timestamps (deterministic; polling-independent):
 *       complete frame ⇔ every required joint valid ∧ root translation valid
 *       enter READY  after ≥ READINESS_ENTER_MS of uninterrupted complete frames
 *       leave READY  after ≥ READINESS_EXIT_MS  of uninterrupted incomplete frames (TEMPORARILY_PARTIAL meanwhile)
 *  2. Window-level clean history (fullBodyWindowCoverage): the exact frozen [30] window that would be submitted must
 *     have EVERY joint mask and EVERY root mask = 1. Training windows had ≥ 99.995 % valid joints, so a window with any
 *     masked required joint is outside the distribution Body V1 was trained on.
 */
import { CANONICAL_BODY_JOINTS, CANONICAL_BODY_JOINT_COUNT, type CanonicalBodyJoint } from "@/perception/canonical/canonicalBodySpec";
import type { CanonicalBodyFrame } from "@/perception/canonical/types";

/** Starting runtime values (not model parameters). */
export const READINESS_ENTER_MS = 400;
export const READINESS_EXIT_MS = 300;

/** Full Body requirement of Body Actions V1: every CanonicalBody V1 joint and the root (translation) channel. */
export const FULL_BODY_REQUIRED_JOINTS: readonly CanonicalBodyJoint[] = CANONICAL_BODY_JOINTS;
export const FULL_BODY_REQUIRES_ROOT = true;

export type BodyRegion = "head" | "shoulders" | "elbows" | "wrists" | "hips" | "knees" | "ankles" | "root";
/** Anatomical regions for diagnostics / guidance, by canonical joint name (left first). */
export const BODY_REGIONS: readonly { region: BodyRegion; joints: readonly CanonicalBodyJoint[] }[] = [
  { region: "head", joints: ["head"] },
  { region: "shoulders", joints: ["leftShoulder", "rightShoulder", "shoulderCenter"] },
  { region: "elbows", joints: ["leftElbow", "rightElbow"] },
  { region: "wrists", joints: ["leftWrist", "rightWrist"] },
  { region: "hips", joints: ["leftHip", "rightHip", "pelvis"] },
  { region: "knees", joints: ["leftKnee", "rightKnee"] },
  { region: "ankles", joints: ["leftAnkle", "rightAnkle"] },
  { region: "root", joints: [] },
];

/** "disabled" is never produced by the gate itself: the runtime reports it when the TrackingMode excludes Body V1. */
export type BodyReadinessStatus = "disabled" | "acquiring" | "ready" | "temporarily_partial" | "not_ready";
/** visible = valid in the newest frame; temporarily_missing = invalid now but valid < EXIT ms ago; missing otherwise. */
export type JointPresence = "visible" | "temporarily_missing" | "missing";

export type BodyReadinessState = {
  status: BodyReadinessStatus;
  requiredJoints: readonly CanonicalBodyJoint[];
  requiresRoot: boolean;
  joints: Record<CanonicalBodyJoint, JointPresence>;
  root: JointPresence;
  /** Root translation valid in the newest frame. */
  rootValid: boolean;
  /** Newest frame satisfies every requirement. */
  frameComplete: boolean;
  visibleJoints: CanonicalBodyJoint[];
  /** Required joints invalid in the newest frame (temporarily or persistently). */
  missingJoints: CanonicalBodyJoint[];
  /** Regions with at least one missing required joint ("root" when the root is invalid). */
  missingRegions: BodyRegion[];
  /** Observation-time stamps (ms, same clock as MotionObservation.timestamp). */
  completeSince: number | null;
  readySince: number | null;
  partialSince: number | null;
  lastFrameMs: number | null;
  enterMs: number;
  exitMs: number;
};

export type ReadinessTransition = { from: BodyReadinessStatus; to: BodyReadinessStatus; atMs: number };

const J = CANONICAL_BODY_JOINT_COUNT;
const REQUIRED_INDEX = FULL_BODY_REQUIRED_JOINTS.map((name) => CANONICAL_BODY_JOINTS.indexOf(name));

export function isFullBodyFrame(frame: CanonicalBodyFrame): boolean {
  return REQUIRED_INDEX.every((j) => frame.joints[j].valid) && (!FULL_BODY_REQUIRES_ROOT || frame.translation.valid);
}

/** Deterministic hysteresis state machine, advanced once per observation (stream time). */
export class BodyReadinessGate {
  private status: BodyReadinessStatus = "not_ready";
  private completeSince: number | null = null;
  private readySince: number | null = null;
  private partialSince: number | null = null;
  private lastFrame: CanonicalBodyFrame | null = null;
  private lastValidMs = new Array<number>(J).fill(-Infinity);
  private lastRootValidMs = -Infinity;

  constructor(readonly enterMs = READINESS_ENTER_MS, readonly exitMs = READINESS_EXIT_MS) {}

  get current(): BodyReadinessStatus { return this.status; }
  /** Body V1 may run on a clean window: READY, or READY tolerating a brief partial flicker. */
  get allowsInference(): boolean { return this.status === "ready" || this.status === "temporarily_partial"; }

  /**
   * Fresh acquisition (e.g. the TrackingMode changed): no readiness is carried over; a complete newest frame starts
   * the enter period NOW. Whether Body Actions may run at all is the caller's capability decision, not the gate's.
   */
  restartAcquisition(): ReadinessTransition {
    const from = this.status;
    const at = this.lastFrame?.timestampMs ?? 0;
    const complete = !!this.lastFrame && isFullBodyFrame(this.lastFrame);
    this.readySince = this.partialSince = null;
    this.completeSince = complete ? at : null;
    this.status = complete ? "acquiring" : "not_ready";
    return { from, to: this.status, atMs: at };
  }

  /** Session boundary: forget everything. */
  reset(): void {
    this.status = "not_ready";
    this.completeSince = this.readySince = this.partialSince = null;
    this.lastFrame = null;
    this.lastValidMs.fill(-Infinity);
    this.lastRootValidMs = -Infinity;
  }

  update(frame: CanonicalBodyFrame): ReadinessTransition | null {
    const t = frame.timestampMs;
    this.lastFrame = frame;
    for (let j = 0; j < J; j++) if (frame.joints[j].valid) this.lastValidMs[j] = t;
    if (frame.translation.valid) this.lastRootValidMs = t;
    const from = this.status;
    if (isFullBodyFrame(frame)) {
      this.completeSince ??= t;
      this.partialSince = null;
      if (from === "ready" || from === "temporarily_partial") this.status = "ready";
      else if (t - this.completeSince >= this.enterMs) { this.status = "ready"; this.readySince = t; }
      else this.status = "acquiring";
    } else {
      this.completeSince = null;
      if (from === "ready") { this.status = "temporarily_partial"; this.partialSince = t; }
      if (this.status === "temporarily_partial" && t - this.partialSince! >= this.exitMs) { this.status = "not_ready"; this.readySince = null; this.partialSince = null; }
      else if (this.status === "acquiring") this.status = "not_ready";
    }
    return this.status === from ? null : { from, to: this.status, atMs: t };
  }

  snapshot(): BodyReadinessState {
    const f = this.lastFrame;
    const t = f?.timestampMs ?? -Infinity;
    const presence = (valid: boolean, lastValid: number): JointPresence =>
      valid ? "visible" : t - lastValid < this.exitMs ? "temporarily_missing" : "missing";
    const joints = Object.fromEntries(CANONICAL_BODY_JOINTS.map((name, j) => [name, presence(!!f?.joints[j].valid, this.lastValidMs[j])])) as Record<CanonicalBodyJoint, JointPresence>;
    const rootValid = !!f?.translation.valid;
    const missingJoints = FULL_BODY_REQUIRED_JOINTS.filter((name) => joints[name] !== "visible");
    const missingRegions = BODY_REGIONS.filter(({ region, joints: js }) => region === "root" ? FULL_BODY_REQUIRES_ROOT && !rootValid : js.some((j) => missingJoints.includes(j))).map((r) => r.region);
    return {
      status: this.status, requiredJoints: FULL_BODY_REQUIRED_JOINTS, requiresRoot: FULL_BODY_REQUIRES_ROOT,
      joints, root: presence(rootValid, this.lastRootValidMs), rootValid, frameComplete: !!f && isFullBodyFrame(f),
      visibleJoints: FULL_BODY_REQUIRED_JOINTS.filter((name) => joints[name] === "visible"), missingJoints, missingRegions,
      completeSince: this.completeSince, readySince: this.readySince, partialSince: this.partialSince, lastFrameMs: f ? f.timestampMs : null,
      enterMs: this.enterMs, exitMs: this.exitMs,
    };
  }
}

/** Clean-history rule on the EXACT window that would be submitted (read-only view of its masks). */
export type WindowCoverage = { clean: boolean; incompleteJoints: { joint: CanonicalBodyJoint; validSteps: number }[]; rootSteps: number; T: number };
export function fullBodyWindowCoverage(tensors: { mask: Float32Array; rootMask: Float32Array }): WindowCoverage {
  const T = tensors.rootMask.length;
  const incompleteJoints: WindowCoverage["incompleteJoints"] = [];
  for (const j of REQUIRED_INDEX) {
    let n = 0;
    for (let t = 0; t < T; t++) n += tensors.mask[t * J + j] === 1 ? 1 : 0;
    if (n < T) incompleteJoints.push({ joint: CANONICAL_BODY_JOINTS[j], validSteps: n });
  }
  let rootSteps = 0;
  for (let t = 0; t < T; t++) rootSteps += tensors.rootMask[t] === 1 ? 1 : 0;
  return { clean: incompleteJoints.length === 0 && (!FULL_BODY_REQUIRES_ROOT || rootSteps === T), incompleteJoints, rootSteps, T };
}

const PRETTY: Record<CanonicalBodyJoint, string> = {
  pelvis: "pelvis", shoulderCenter: "shoulder centre", head: "head", leftShoulder: "left shoulder", leftElbow: "left elbow",
  leftWrist: "left wrist", rightShoulder: "right shoulder", rightElbow: "right elbow", rightWrist: "right wrist", leftHip: "left hip",
  leftKnee: "left knee", leftAnkle: "left ankle", rightHip: "right hip", rightKnee: "right knee", rightAnkle: "right ankle",
};
export const jointLabel = (j: CanonicalBodyJoint) => PRETTY[j];

/** Actionable, deliberately non-committal guidance derived from WHICH anatomy is missing. Null when nothing to say. */
export function readinessGuidance(s: BodyReadinessState): string | null {
  if (s.status === "disabled" || s.status === "ready") return null;
  if (s.lastFrameMs === null || s.visibleJoints.length === 0) return "Step into the camera view — no body detected.";
  const missing = new Set(s.missingJoints);
  const both = (a: CanonicalBodyJoint, b: CanonicalBodyJoint) => missing.has(a) && missing.has(b);
  if (both("leftKnee", "rightKnee") && both("leftAnkle", "rightAnkle")) return "Move back — lower body is outside the frame.";
  if (both("leftAnkle", "rightAnkle")) return "Move back until your feet are visible.";
  if (missing.has("leftHip") || missing.has("rightHip") || missing.has("pelvis") || !s.rootValid) return "Make sure your hips and full body are visible.";
  const sides = new Set([...missing].map((j) => (j.startsWith("left") ? "L" : j.startsWith("right") ? "R" : "C")));
  if (missing.size && !sides.has("C") && sides.size === 1) return "Center yourself in the camera.";
  if (missing.size) return "Make sure your whole body is visible.";
  if (s.status === "temporarily_partial") return null;
  return "Full body visible — hold on while it is confirmed…";
}
