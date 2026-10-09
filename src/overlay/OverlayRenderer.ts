/**
 * Draws a RawTrackingFrame on a 2D canvas that sits exactly on top of the
 * <video>. Uses keypoint NAMES and named connections only.
 * Colors encode ANATOMICAL side (left = amber, right = cyan) so left/right
 * semantics can be verified visually with the preview mirrored or not.
 * Unreliable body joints (visibility below the shared threshold) are drawn
 * hollow/gray and dashed; hands failing the quality checks are gray/dashed.
 */
import type { RawKeypoint, RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { BODY_CONNECTIONS, HAND_CONNECTIONS, type BodyKeypointName } from "@/tracking/types/keypoints";
import { RELIABLE_BODY_VISIBILITY } from "@/motion/observationValidity";
import { toDisplayPoint } from "./presentation";

export type OverlayOptions = {
  mirrored: boolean;
  showBody: boolean;
  showHands: boolean;
};

const LEFT = "#ffb020";
const RIGHT = "#22d3ee";
const CENTER = "#e5e7eb";
/** Body joints: reliable = solid side color; unreliable (a tracker guess) = hollow gray. */
const UNRELIABLE = "#9ca3af";
const INVALID_HAND = "#9ca3af";

const sideColor = (name: string) => (name.startsWith("left") ? LEFT : name.startsWith("right") ? RIGHT : CENTER);
const reliable = (k: RawKeypoint) => k.confidence >= RELIABLE_BODY_VISIBILITY;

export function drawOverlay(ctx: CanvasRenderingContext2D, frame: RawTrackingFrame | null, options: OverlayOptions): void {
  const { width, height } = ctx.canvas;
  ctx.clearRect(0, 0, width, height);
  if (!frame) return;
  const scale = Math.max(1, width / 640);
  const pt = (k: RawKeypoint) => toDisplayPoint(k.image, width, height, options.mirrored);
  const line = (a: RawKeypoint, b: RawKeypoint) => {
    const pa = pt(a);
    const pb = pt(b);
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.stroke();
  };

  if (options.showBody && frame.body) {
    const k = frame.body.keypoints;
    ctx.lineWidth = 3 * scale;
    for (const [a, b] of BODY_CONNECTIONS) {
      const ok = reliable(k[a]) && reliable(k[b]);
      ctx.strokeStyle = !ok ? UNRELIABLE : sideColor(a) === sideColor(b) ? sideColor(a) : CENTER;
      ctx.globalAlpha = ok ? 0.9 : 0.35;
      ctx.setLineDash(ok ? [] : [4 * scale, 4 * scale]);
      line(k[a], k[b]);
    }
    ctx.setLineDash([]);
    for (const name of Object.keys(k) as BodyKeypointName[]) {
      const kp = k[name];
      const p = pt(kp);
      ctx.beginPath();
      ctx.arc(p.x, p.y, 4 * scale, 0, Math.PI * 2);
      if (reliable(kp)) {
        ctx.globalAlpha = 0.95;
        ctx.fillStyle = sideColor(name);
        ctx.fill();
      } else {
        ctx.globalAlpha = 0.6;
        ctx.strokeStyle = UNRELIABLE;
        ctx.lineWidth = 1.5 * scale;
        ctx.stroke();
      }
    }
    // Text labels are drawn unmirrored so they stay readable.
    ctx.globalAlpha = 1;
    ctx.font = `bold ${14 * scale}px ui-sans-serif, system-ui, sans-serif`;
    for (const [name, label] of [
      ["leftShoulder", "L"],
      ["rightShoulder", "R"],
    ] as const) {
      if (!reliable(k[name])) continue;
      const p = pt(k[name]);
      ctx.fillStyle = sideColor(name);
      ctx.fillText(label, p.x - 5 * scale, p.y - 10 * scale);
    }
  }

  if (options.showHands) {
    for (const hand of frame.hands) {
      const valid = hand.quality.valid;
      const color = !valid ? INVALID_HAND : hand.side === "left" ? LEFT : RIGHT;
      const k = hand.keypoints;
      ctx.globalAlpha = valid ? 1 : 0.7;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2 * scale;
      ctx.setLineDash(valid ? [] : [3 * scale, 3 * scale]);
      for (const [a, b] of HAND_CONNECTIONS) line(k[a], k[b]);
      ctx.setLineDash([]);
      for (const kp of Object.values(k)) {
        const p = pt(kp);
        ctx.fillStyle = valid ? "#ffffff" : INVALID_HAND;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 2.5 * scale, 0, Math.PI * 2);
        ctx.fill();
      }
      const w = pt(k.wrist);
      const t = hand.track;
      const flags = [!valid ? "INVALID" : "", hand.quality.truncated ? "truncated" : ""].filter(Boolean).join(" ");
      ctx.globalAlpha = 1;
      ctx.fillStyle = hand.side === "left" ? LEFT : RIGHT;
      ctx.font = `bold ${13 * scale}px ui-sans-serif, system-ui, sans-serif`;
      ctx.fillText(`${hand.side === "left" ? "L" : "R"} hand #${t.trackId}`, w.x + 8 * scale, w.y + 16 * scale);
      ctx.font = `${11 * scale}px ui-sans-serif, system-ui, sans-serif`;
      const cost = t.sideCost ? ` · L${t.sideCost.left.toFixed(2)}/R${t.sideCost.right.toFixed(2)}` : "";
      ctx.fillText(`${t.sideMethod} · ${t.trackAgeFrames}f${cost}${flags ? " · " + flags : ""}`, w.x + 8 * scale, w.y + 30 * scale);
    }
  }
  ctx.globalAlpha = 1;
}
