/**
 * PUBLIC tracking contract of the SDK. Owned by the SDK: no MediaPipe, ONNX Runtime or internal model types.
 *
 * Coordinate spaces (see README "Coordinates"):
 *  - `image`: normalized coordinates of the SOURCE video frame, UNMIRRORED. x → right, y → down; (0,0) = top-left,
 *    (1,1) = bottom-right of `TrackingFrame.image`. Values slightly outside [0, 1] mean the tracker placed the point
 *    outside the frame. Mirroring is a display concern only (see `imageToViewport`).
 *  - `world`: meters, right-handed, camera-aligned axes: +X = the SUBJECT'S anatomical left, +Y = up, +Z = toward the
 *    camera. Body points are relative to the pelvis (hip midpoint). Monocular estimate — not sensor depth.
 *  - `left` / `right` always mean the SUBJECT'S anatomical side, never the side of the image.
 */

export type Vec2 = { x: number; y: number };
export type Vec3 = { x: number; y: number; z: number };
/** The subject's anatomical side. */
export type Side = "left" | "right";

/** Public body joints: the set common to mainstream pose estimators, plus two derived midpoints. */
export const BODY_JOINTS = [
  "nose", "leftEye", "rightEye", "leftEar", "rightEar",
  /** derived: midpoint of the shoulders */
  "neck",
  "leftShoulder", "rightShoulder", "leftElbow", "rightElbow", "leftWrist", "rightWrist",
  /** derived: midpoint of the hips (origin of body `world` coordinates) */
  "pelvis",
  "leftHip", "rightHip", "leftKnee", "rightKnee", "leftAnkle", "rightAnkle",
] as const;
export type BodyJointName = (typeof BODY_JOINTS)[number];

/** The 21 hand landmarks: wrist, then each finger from its base to its tip. */
export const HAND_JOINTS = [
  "wrist",
  "thumbCmc", "thumbMcp", "thumbIp", "thumbTip",
  "indexMcp", "indexPip", "indexDip", "indexTip",
  "middleMcp", "middlePip", "middleDip", "middleTip",
  "ringMcp", "ringPip", "ringDip", "ringTip",
  "pinkyMcp", "pinkyPip", "pinkyDip", "pinkyTip",
] as const;
export type HandJointName = (typeof HAND_JOINTS)[number];

/** Filtered first derivative. `image`: normalized image units per second. `world`: meters per second. */
export type PointVelocity = { image: Vec2; world: Vec3 | null };

export interface TrackedPoint {
  /** Normalized source-image position (unmirrored; x right, y down). */
  image: Vec2;
  /** Position in meters (see the coordinate notes above); null when no meaningful 3D position exists. */
  world: Vec3 | null;
  /** Usable this frame: body — tracker visibility ≥ 0.5; hand — the hand passed quality checks. */
  visible: boolean;
  /**
   * Body: the tracker's measured per-landmark visibility ∈ [0, 1].
   * Hand: NOT a per-landmark measurement (the hand tracker provides none) — 1 when the hand is usable, else 0.
   */
  confidence: number;
  /** null until the point has been visible in two consecutive samples of the same track. */
  velocity: PointVelocity | null;
}

export interface TrackedBody {
  joints: Record<BodyJointName, TrackedPoint>;
  /**
   * Unit vector of the direction the torso faces, in world axes, projected onto the floor plane (y = 0).
   * (0, 0, 1) = facing the camera. null when the shoulders are not both visible.
   */
  facing: Vec3 | null;
  /** Approximate pelvis position relative to the camera (meters). Depth is a coarse pinhole estimate. */
  root: { position: Vec3; confidence: number } | null;
}

/**
 * Where a hand's 3D `world` positions come from:
 *  - "estimated": placed in body space from the hand's image position and the visible body (monocular estimate);
 *  - "unavailable": no usable body this frame — `joints[*].world` is null; use `shape` and `palm` instead.
 */
export type HandWorldPlacement = "estimated" | "unavailable";

export interface PalmInfo {
  /** Normalized image position of the palm center (mean of the wrist and the four finger bases). */
  center: Vec2;
  /** Unit vector wrist → middle-finger base, in image PIXEL axes (x right, y down), so angles are not distorted. null if degenerate. */
  imageDirection: Vec2 | null;
  /** Angle of `imageDirection` in radians (atan2(y, x)): 0 = pointing right, −π/2 = pointing up, π/2 = down. */
  imageAngle: number | null;
  /** Unit vector the palm faces, in world axes ((0, 0, 1) = toward the camera). null if the palm is degenerate. */
  normal: Vec3 | null;
  /** Unit vector wrist → middle-finger base, in world axes. null if degenerate. */
  direction: Vec3 | null;
}

export interface TrackedHand {
  side: Side;
  /** Stable while the same physical hand is followed; a new id means a new hand track. */
  trackId: number;
  joints: Record<HandJointName, TrackedPoint>;
  /** Measured hand shape: every joint relative to the wrist, meters, world axes. null when the geometry is unusable. */
  shape: Record<HandJointName, Vec3> | null;
  palm: PalmInfo;
  worldPlacement: HandWorldPlacement;
  quality: {
    /** Usable for interaction and recognition. */
    valid: boolean;
    /** At least one landmark lies outside the image. */
    truncated: boolean;
    /** The hand is too small in the image to be reliable. */
    tooSmall: boolean;
    /** Hand bounding-box diagonal as a fraction of the image height. */
    size: number;
  };
}

export interface TrackingFrame {
  /** Capture time of the source video frame, ms (monotonic clock: performance.now()). */
  timestamp: number;
  /** 0, 1, 2, … within the current session. */
  frameIndex: number;
  /** Changes every time tracking (re)starts. */
  sessionId: string;
  /** Size of the source video frame in pixels. */
  image: { width: number; height: number };
  body: TrackedBody | null;
  hands: { left: TrackedHand | null; right: TrackedHand | null };
}
