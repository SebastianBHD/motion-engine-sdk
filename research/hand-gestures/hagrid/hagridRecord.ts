/**
 * HaGRIDv2 annotation record → typed, validated structures (format knowledge only: no association,
 * no canonical mapping, no dataset policy).
 *
 * One record of `annotations/<split>/<source>.json` (`{ "<image uuid>": record }`), as parsed JSON:
 *   bboxes          [[x, y, w, h], …]   COCO-style, normalized to image width/height, top-left origin
 *   labels          ["<label>", …]       one per box
 *   hand_landmarks  [[[x, y] × 21] | [], …]  one entry per box, MediaPipe hand topology, image-normalized;
 *                                        the i-th entry is NOT guaranteed to belong to the i-th box
 *   united_bbox, united_label, user_id, meta   (not needed by the hand adapter)
 * The shape is never trusted: every field is checked.
 */
import type { Vec2 } from "@/math/types";

export const HAGRID_LANDMARKS_PER_HAND = 21;

export type HagridBox = { x: number; y: number; w: number; h: number };

export type HagridLandmarkStatus = "ok" | "empty" | "notList" | "wrongCount" | "wrongDims" | "nonNumeric" | "nonFinite";

export type HagridLandmarkSet = {
  /** Index in `hand_landmarks`. */
  index: number;
  status: HagridLandmarkStatus;
  /** 21 points in the SOURCE (HaGRID) order when status = ok, else null. */
  points: Vec2[] | null;
};

export type HagridRecord = {
  /** One entry per box; null = malformed box (not a positive-size finite [x, y, w, h]). */
  boxes: (HagridBox | null)[];
  labels: string[];
  landmarkSets: HagridLandmarkSet[];
};

export type HagridParseResult = { ok: true; record: HagridRecord } | { ok: false; reason: "notAnObject" | "missingArrays" | "lengthMismatch" };

const isNum = (v: unknown): v is number => typeof v === "number";

function parseBox(raw: unknown): HagridBox | null {
  if (!Array.isArray(raw) || raw.length !== 4 || !raw.every(isNum)) return null;
  const [x, y, w, h] = raw as number[];
  if (![x, y, w, h].every(Number.isFinite) || !(w > 0) || !(h > 0)) return null;
  return { x, y, w, h };
}

export function parseHagridLandmarkSet(raw: unknown, index: number): HagridLandmarkSet {
  const fail = (status: HagridLandmarkStatus): HagridLandmarkSet => ({ index, status, points: null });
  if (!Array.isArray(raw)) return fail("notList");
  if (raw.length === 0) return fail("empty");
  if (raw.length !== HAGRID_LANDMARKS_PER_HAND) return fail("wrongCount");
  if (!raw.every((p) => Array.isArray(p) && p.length === 2)) return fail("wrongDims");
  const pairs = raw as unknown[][];
  if (!pairs.every((p) => p.every(isNum))) return fail("nonNumeric");
  const points = pairs.map((p) => ({ x: p[0] as number, y: p[1] as number }));
  if (!points.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))) return fail("nonFinite");
  return { index, status: "ok", points };
}

export function parseHagridRecord(raw: unknown): HagridParseResult {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return { ok: false, reason: "notAnObject" };
  const r = raw as Record<string, unknown>;
  const { bboxes, labels, hand_landmarks: lms } = r;
  if (!Array.isArray(bboxes) || !Array.isArray(labels) || !Array.isArray(lms)) return { ok: false, reason: "missingArrays" };
  if (bboxes.length !== labels.length || bboxes.length !== lms.length) return { ok: false, reason: "lengthMismatch" };
  return {
    ok: true,
    record: {
      boxes: bboxes.map(parseBox),
      labels: labels.map((l) => (typeof l === "string" ? l : "")),
      landmarkSets: lms.map(parseHagridLandmarkSet),
    },
  };
}
