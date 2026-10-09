/**
 * Optional developer helper (import from "motion-engine-sdk/debug"): draws a public TrackingFrame onto a 2D canvas
 * laid over the video preview. Not used by the engine; the core SDK stays headless.
 *
 * Colors encode the SUBJECT'S anatomical side (left = amber, right = cyan), so left/right semantics stay verifiable
 * whether or not the preview is mirrored. Invisible / unusable points are drawn grey and dashed.
 */
import type { BodyJointName, HandJointName, TrackingFrame, TrackedPoint, Vec2 } from "../output/types";
import { imageToViewport, type ObjectFit } from "../output/viewport";

export type DrawTrackingOptions = {
  /** The preview is displayed mirrored (selfie view). Default false. */
  mirrored?: boolean;
  /** How the video is fitted in the canvas area (match the preview's CSS object-fit). Default "contain". */
  fit?: ObjectFit;
  body?: boolean;
  hands?: boolean;
  /** Clear the canvas first. Default true. */
  clear?: boolean;
};

const LEFT = "#ffb020";
const RIGHT = "#22d3ee";
const CENTER = "#e5e7eb";
const HIDDEN = "#9ca3af";

export const BODY_CONNECTIONS: ReadonlyArray<readonly [BodyJointName, BodyJointName]> = [
  ["leftEar", "leftEye"], ["leftEye", "nose"], ["nose", "rightEye"], ["rightEye", "rightEar"],
  ["leftShoulder", "rightShoulder"], ["leftShoulder", "leftElbow"], ["leftElbow", "leftWrist"],
  ["rightShoulder", "rightElbow"], ["rightElbow", "rightWrist"],
  ["leftShoulder", "leftHip"], ["rightShoulder", "rightHip"], ["leftHip", "rightHip"],
  ["leftHip", "leftKnee"], ["leftKnee", "leftAnkle"], ["rightHip", "rightKnee"], ["rightKnee", "rightAnkle"],
];

export const HAND_CONNECTIONS: ReadonlyArray<readonly [HandJointName, HandJointName]> = [
  ["wrist", "thumbCmc"], ["thumbCmc", "thumbMcp"], ["thumbMcp", "thumbIp"], ["thumbIp", "thumbTip"],
  ["wrist", "indexMcp"], ["indexMcp", "indexPip"], ["indexPip", "indexDip"], ["indexDip", "indexTip"],
  ["indexMcp", "middleMcp"], ["middleMcp", "middlePip"], ["middlePip", "middleDip"], ["middleDip", "middleTip"],
  ["middleMcp", "ringMcp"], ["ringMcp", "ringPip"], ["ringPip", "ringDip"], ["ringDip", "ringTip"],
  ["ringMcp", "pinkyMcp"], ["wrist", "pinkyMcp"], ["pinkyMcp", "pinkyPip"], ["pinkyPip", "pinkyDip"], ["pinkyDip", "pinkyTip"],
];

const sideColor = (name: string) => (name.startsWith("left") ? LEFT : name.startsWith("right") ? RIGHT : CENTER);

/** Draws `frame` (or just clears when null). The canvas is assumed to cover the preview element exactly. */
export function drawTracking(ctx: CanvasRenderingContext2D, frame: TrackingFrame | null, options: DrawTrackingOptions = {}): void {
  const { width, height } = ctx.canvas;
  if (options.clear !== false) ctx.clearRect(0, 0, width, height);
  if (!frame) return;
  const view = { width, height, sourceWidth: frame.image.width, sourceHeight: frame.image.height, fit: options.fit, mirrored: options.mirrored };
  const at = (p: TrackedPoint): Vec2 => imageToViewport(p.image, view);
  const scale = Math.max(1, width / 640);
  const segment = (a: TrackedPoint, b: TrackedPoint) => {
    const pa = at(a), pb = at(b);
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.stroke();
  };
  const dot = (p: TrackedPoint, r: number, color: string, filled: boolean) => {
    const c = at(p);
    ctx.beginPath();
    ctx.arc(c.x, c.y, r * scale, 0, Math.PI * 2);
    if (filled) {
      ctx.fillStyle = color;
      ctx.fill();
    } else {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5 * scale;
      ctx.stroke();
    }
  };

  if (options.body !== false && frame.body) {
    const j = frame.body.joints;
    ctx.lineWidth = 3 * scale;
    for (const [a, b] of BODY_CONNECTIONS) {
      const ok = j[a].visible && j[b].visible;
      ctx.strokeStyle = !ok ? HIDDEN : sideColor(a) === sideColor(b) ? sideColor(a) : CENTER;
      ctx.globalAlpha = ok ? 0.9 : 0.35;
      ctx.setLineDash(ok ? [] : [4 * scale, 4 * scale]);
      segment(j[a], j[b]);
    }
    ctx.setLineDash([]);
    for (const [name, p] of Object.entries(j) as [BodyJointName, TrackedPoint][]) {
      ctx.globalAlpha = p.visible ? 0.95 : 0.6;
      dot(p, 4, p.visible ? sideColor(name) : HIDDEN, p.visible);
    }
  }

  if (options.hands !== false) {
    for (const hand of [frame.hands.left, frame.hands.right]) {
      if (!hand) continue;
      const color = !hand.quality.valid ? HIDDEN : hand.side === "left" ? LEFT : RIGHT;
      ctx.globalAlpha = hand.quality.valid ? 1 : 0.7;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2 * scale;
      ctx.setLineDash(hand.quality.valid ? [] : [3 * scale, 3 * scale]);
      for (const [a, b] of HAND_CONNECTIONS) segment(hand.joints[a], hand.joints[b]);
      ctx.setLineDash([]);
      for (const p of Object.values(hand.joints)) dot(p, 2.5, hand.quality.valid ? "#ffffff" : HIDDEN, true);
    }
  }
  ctx.globalAlpha = 1;
}
