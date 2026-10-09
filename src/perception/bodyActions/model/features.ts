import type { BodyWindow } from "../../windows";
import type { TrainingStatistics } from "./contract";

/** NumPy/PyTorch float32 subtract → divide → multiply, INCLUDING signed zero for missing coordinates. */
export function encodeBodyActionInput(tensors: BodyWindow["tensors"], stats: TrainingStatistics): Float32Array {
  const { positions, mask, root, rootMask } = tensors;
  for (const [key, data, size] of [["positions", positions, 1350], ["mask", mask, 450], ["root", root, 90], ["rootMask", rootMask, 30]] as const) {
    if (data.length !== size || !data.every(Number.isFinite)) throw new Error(`Invalid/non-finite model input: ${key}`);
  }
  if (!mask.every(x => x === 0 || x === 1) || !rootMask.every(x => x === 0 || x === 1)) throw new Error("Model input validity must be binary");
  const out = new Float32Array(30 * 64);
  const f = Math.fround;
  for (let t = 0; t < 30; t++) {
    for (let j = 0; j < 16; j++) {
      const v = j < 15 ? mask[t * 15 + j] : rootMask[t];
      for (let c = 0; c < 3; c++) {
        const x = j < 15 ? positions[(t * 15 + j) * 3 + c] : root[t * 3 + c];
        const mean = j < 15 ? stats.jointMean[j][c] : stats.rootMean[c];
        const std = j < 15 ? stats.jointStd[j][c] : stats.rootStd[c];
        out[t * 64 + j * 4 + c] = f(f(f(x - f(mean)) / f(std)) * v);
      }
      out[t * 64 + j * 4 + 3] = v;
    }
  }
  if (!out.every(Number.isFinite)) throw new Error("Non-finite standardized model input");
  return out;
}
