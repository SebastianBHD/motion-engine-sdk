/**
 * Hand Gestures view-models: Hand A / Hand B / Pair exactly as the runtime reports them (raw hypotheses, no
 * routing, no thresholds). "No hand input" means the model was not called — never the no_gesture class.
 */
import type { HandGesturePrediction } from "@/perception/handGestures/model/prediction";
import type { HandGestureInputStatus, HandGestureSnapshot, HandHypothesisKind } from "@/perception/handGestures/runtime/HandGestureRuntime";
import type { Tone } from "./tone";

export const HAND_STATUS_TEXT: Record<HandGestureInputStatus, string> = {
  waitingForCamera: "WAITING FOR CAMERA",
  trackingStale: "TRACKING STALE",
  noHandInput: "NO HAND INPUT",
  handInput: "HAND INPUT",
};
export const HAND_SLOT_TITLE: Record<HandHypothesisKind, string> = { handA: "HAND A", handB: "HAND B", pair: "PAIR" };

export type HandSlotVM = {
  slot: HandHypothesisKind;
  title: string;
  present: boolean;
  label: string | null;
  probability: number | null;
  /** Shown under the value: "hypothesis", "not present", status… */
  detail: string;
  tone: Tone;
};

export function selectHandSlots(h: HandGestureSnapshot): [HandSlotVM, HandSlotVM, HandSlotVM] {
  const cycle = h.inputStatus === "handInput" ? h.cycle : null;
  const model = h.modelStatus !== "ready" ? (h.modelStatus === "error" ? "model error" : "loading model") : null;
  const status = model ?? HAND_STATUS_TEXT[h.inputStatus].toLowerCase();
  const slot = (kind: HandHypothesisKind, p: HandGesturePrediction | null | undefined, missing: string, note: string): HandSlotVM =>
    p ? { slot: kind, title: HAND_SLOT_TITLE[kind], present: true, label: p.className, probability: p.confidence, detail: note, tone: kind === "pair" ? "info" : "good" }
      : { slot: kind, title: HAND_SLOT_TITLE[kind], present: false, label: null, probability: null, detail: missing, tone: model === "model error" ? "bad" : "neutral" };
  return [
    slot("handA", cycle?.handA, status, "single hand"),
    slot("handB", cycle?.handB, cycle ? "not present" : status, "single hand"),
    slot("pair", cycle?.pair, cycle ? "n/a · one hand" : status, "hypothesis · not routed"),
  ];
}

export const handPrediction = (h: HandGestureSnapshot, kind: HandHypothesisKind): HandGesturePrediction | null =>
  h.inputStatus === "handInput" ? (h.cycle?.[kind] ?? null) : null;
