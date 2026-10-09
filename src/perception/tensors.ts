/**
 * Model-input tensor contracts (float32, row-major / C order, masks 1.0 = valid, 0.0 = missing).
 * TS produces ONE sample (no batch axis); a model's inputs add a leading batch axis "B".
 * Only raw normalized coordinates + binary masks are exposed: velocities, bone vectors,
 * angles are for the model graph to derive (smaller TS/Python parity surface), and
 * source confidences are never inputs (they would reveal the sensor).
 */
import { CANONICAL_BODY_JOINT_COUNT } from "./canonical/canonicalBodySpec";
import { CANONICAL_HAND_JOINT_COUNT } from "./canonical/canonicalHandSpec";

export type TensorDType = "float32";
export type Dim = number | "B" | "T";

export type TensorLayout = Readonly<Record<string, readonly Dim[]>>;

const J = CANONICAL_BODY_JOINT_COUNT;
const H = CANONICAL_HAND_JOINT_COUNT;

/** Body action window. */
export const BODY_WINDOW_LAYOUT: TensorLayout = Object.freeze({
  positions: ["T", J, 3],
  mask: ["T", J],
  root: ["T", 3],
  rootMask: ["T"],
});

/** Static hand (one timestep). */
export const HAND_FRAME_LAYOUT: TensorLayout = Object.freeze({
  local: [H, 3],
  orientation: [6],
  handMask: [1],
});

/** Temporal hand window (one side, canonical right-handed). */
export const HAND_WINDOW_LAYOUT: TensorLayout = Object.freeze({
  local: ["T", H, 3],
  orientation: ["T", 6],
  handMask: ["T"],
  wrist: ["T", 3],
  wristMask: ["T"],
});

/** Concrete shape for one sample (T substituted, optional leading batch axis). */
export function concreteShape(layout: readonly Dim[], T: number, batch?: number | "B"): Dim[] {
  const dims = layout.map((d) => (d === "T" ? T : d));
  return batch === undefined ? dims : [batch, ...dims];
}
