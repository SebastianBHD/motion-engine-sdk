/**
 * Hand Gestures V1 — the frozen output-class contract of the static hand-gesture model
 * (research/hand-gestures/docs/hand-gestures-v1-dataset.md). Source-neutral: which dataset labels feed each class is
 * dataset policy (the HaGRID export), not part of this contract.
 *
 * This is the ONLY source file allowed to spell gesture class names (tests/architecture.test.ts):
 * it is a label table for a learned model, never a rule that recognises a gesture.
 *
 * Index = class id = model output index. Changing names, order or count → bump
 * HAND_GESTURES_CLASSES_VERSION (and re-export the dataset).
 */

export const HAND_GESTURES_CLASSES_VERSION = 1 as const;

export type HandGestureClassKind = "background" | "singleHand" | "twoHand";

export const HAND_GESTURES_V1_CLASSES = Object.freeze([
  { id: 0, name: "no_gesture", kind: "background" },
  { id: 1, name: "like", kind: "singleHand" },
  { id: 2, name: "dislike", kind: "singleHand" },
  { id: 3, name: "fist", kind: "singleHand" },
  { id: 4, name: "palm", kind: "singleHand" },
  { id: 5, name: "peace", kind: "singleHand" },
  { id: 6, name: "ok", kind: "singleHand" },
  { id: 7, name: "point", kind: "singleHand" },
  { id: 8, name: "middle_finger", kind: "singleHand" },
  { id: 9, name: "rock", kind: "singleHand" },
  { id: 10, name: "call", kind: "singleHand" },
  { id: 11, name: "one", kind: "singleHand" },
  { id: 12, name: "four", kind: "singleHand" },
  { id: 13, name: "grip", kind: "singleHand" },
  { id: 14, name: "hand_heart", kind: "twoHand" },
  { id: 15, name: "take_picture", kind: "twoHand" },
  { id: 16, name: "timeout", kind: "twoHand" },
] as const satisfies readonly { id: number; name: string; kind: HandGestureClassKind }[]);

export type HandGestureClassName = (typeof HAND_GESTURES_V1_CLASSES)[number]["name"];

export const HAND_GESTURES_V1_CLASS_COUNT = HAND_GESTURES_V1_CLASSES.length;

/** Class names in id order (the model's output labels). */
export const HAND_GESTURES_V1_LABELS: readonly HandGestureClassName[] = Object.freeze(HAND_GESTURES_V1_CLASSES.map((c) => c.name));

export const HAND_GESTURES_V1_BACKGROUND_ID = 0 as const;
