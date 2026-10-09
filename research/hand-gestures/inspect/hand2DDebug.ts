/**
 * Developer view of the hand-gesture 2D path: the RAW 21 image-space points next to the R1
 * palm-frame shape of the same hand, plus orientation / pair values. Text only (tests, scripts,
 * console); no UI. Letters: W wrist, T thumb, I index, M middle, R ring, P pinky; UPPER = fingertip.
 */
import type { Vec2 } from "@/math/types";
import type { CanonicalHand2DFrame } from "@/perception/canonical/canonicalHand2D";
import { CANONICAL_HAND_JOINTS } from "@/perception/canonical/canonicalHandSpec";
import { buildHandGestureStaticFeatures, HAND_GESTURE_FEATURE_LAYOUT } from "@/perception/handGestures/model/hand2DFeatures";

/** thumb / index / middle / ring / pinky have distinct initials. */
const glyph = (joint: string): string => {
  if (joint === "wrist") return "W";
  const letter = joint[0].toUpperCase();
  return joint.endsWith("Tip") ? letter : letter.toLowerCase();
};

/**
 * Plots points into a character grid, fitted to their own extent with ONE scale for both axes
 * (the shape is not stretched). `yDown` = image convention (first row = smallest y).
 */
export function renderPointsAscii(points: readonly Vec2[], names: readonly string[], opts: { cols?: number; rows?: number; yDown: boolean }): string {
  const cols = opts.cols ?? 41;
  const rows = opts.rows ?? 21;
  const finite = points.filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (finite.length === 0) return "(no finite points)";
  const minX = Math.min(...finite.map((p) => p.x));
  const maxX = Math.max(...finite.map((p) => p.x));
  const minY = Math.min(...finite.map((p) => p.y));
  const maxY = Math.max(...finite.map((p) => p.y));
  // Characters are ~2× taller than wide: one y unit spans half as many rows as columns.
  const scale = Math.min((cols - 1) / Math.max(maxX - minX, 1e-12), (2 * (rows - 1)) / Math.max(maxY - minY, 1e-12));
  const grid = Array.from({ length: rows }, () => Array<string>(cols).fill(" "));
  points.forEach((p, i) => {
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) return;
    const c = Math.round((p.x - minX) * scale);
    const r = Math.round(((opts.yDown ? p.y - minY : maxY - p.y) * scale) / 2);
    if (r >= 0 && r < rows && c >= 0 && c < cols) grid[r][c] = glyph(names[i] ?? "?");
  });
  return grid.map((row) => row.join("").replace(/\s+$/, "")).join("\n");
}

const f4 = (v: number) => (Number.isFinite(v) ? v.toFixed(4) : String(v));

/** Multi-line report of one frame: raw vs normalized per slot, then the pair block. */
export function hand2DDebugReport(frame: CanonicalHand2DFrame): string {
  const { features, slots, slotHandIndices, invalidHands } = buildHandGestureStaticFeatures(frame);
  const out: string[] = [`sample ${frame.sampleId}: ${frame.hands.length} hand(s), ${invalidHands} invalid`];
  frame.hands.forEach((h, i) => {
    if (!h.valid) out.push(`  input hand ${i}: INVALID (${h.invalidReason})`);
  });
  (["A", "B"] as const).forEach((name, s) => {
    const shape = slots[s];
    if (!shape) {
      out.push(`slot ${name}: empty (mask 0)`);
      return;
    }
    const raw = frame.hands[slotHandIndices[s]!];
    out.push(
      `slot ${name}: wrist (${f4(shape.wrist.x)}, ${f4(shape.wrist.y)})  palmScale ${f4(shape.palmScale)}  orientation (${f4(shape.orientation.x)}, ${f4(shape.orientation.y)}) [image axes, y down]`,
      "  RAW (image space, y down)",
      renderPointsAscii(raw.joints, CANONICAL_HAND_JOINTS, { yDown: true }).replace(/^/gm, "    "),
      "  R1 LOCAL (palm frame: wrist→middle MCP = up)",
      renderPointsAscii([{ x: 0, y: 0 }, ...shape.local], CANONICAL_HAND_JOINTS, { yDown: false }).replace(/^/gm, "    "),
    );
  });
  const p = HAND_GESTURE_FEATURE_LAYOUT.pair;
  out.push(
    features[p.mask] === 1
      ? `pair: relWrist (${f4(features[p.relWrist])}, ${f4(features[p.relWrist + 1])})  logScaleRatio ${f4(features[p.logScaleRatio])}  relOrient cos ${f4(features[p.relOrient])} sin ${f4(features[p.relOrient + 1])}`
      : "pair: none (mask 0)",
  );
  return out.join("\n");
}
