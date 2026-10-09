// Print the hand-gesture 2D path for one sample: raw image points vs R1 palm-frame shape.
// Dev tooling only (reads a single small file; never scans the dataset).
//
//   node research/shared/run-ts.mjs research/hand-gestures/inspect/inspect-hand2d.ts raw tests/fixtures/tracker-frames/hand-only-victory.raw.json [--mirror] [--sx 1.5 --sy 1]
//   node research/shared/run-ts.mjs research/hand-gestures/inspect/inspect-hand2d.ts hagrid annotations/val/no_gesture.json '#0' 0 [--mirror]
//        (record = image id or '#<n>' for the n-th record; boxes = "0" or "0,1"; file must be ≤ 32 MB)
import { readFileSync, statSync } from "node:fs";
import { adaptHagridSample } from "../hagrid";
import { canonicalHand2DFromRawFrame } from "@/perception/adapters/runtimeHand2DAdapter";
import type { CanonicalHand2DFrame } from "@/perception/canonical/canonicalHand2D";
import { mirrorCanonicalHand2DFrame, scaleCanonicalHand2DFrame } from "@/perception/canonical/canonicalHand2DTransforms";
import { hand2DDebugReport } from "./hand2DDebug";
import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";

const MAX_BYTES = 32 * 2 ** 20;
const args = process.argv.slice(2);
const flag = (name: string) => args.includes(name);
const option = (name: string) => {
  const i = args.indexOf(name);
  return i >= 0 ? Number(args[i + 1]) : undefined;
};
const positional = args.filter((a, i) => !a.startsWith("--") && !(i > 0 && args[i - 1].startsWith("--s")));
const [mode, file, recordArg, boxesArg] = positional;

function load(): CanonicalHand2DFrame {
  if (!file) throw new Error("missing file");
  if (statSync(file).size > MAX_BYTES) throw new Error(`${file} is larger than 32 MB; pick a small file`);
  const json = JSON.parse(readFileSync(file, "utf8"));
  if (mode === "raw") return canonicalHand2DFromRawFrame(json as RawTrackingFrame);
  if (mode === "hagrid") {
    const keys = Object.keys(json);
    const imageId = recordArg?.startsWith("#") ? keys[Number(recordArg.slice(1))] : recordArg;
    if (!imageId || !(imageId in json)) throw new Error(`record ${recordArg} not found`);
    const boxIndices = (boxesArg ?? "0").split(",").map(Number);
    const r = adaptHagridSample({ imageId, record: json[imageId], boxIndices });
    if (!r.ok) throw new Error(`rejected: ${r.reason} (box ${r.boxIndex}); associations ${JSON.stringify(r.associations)}`);
    return r.frame;
  }
  throw new Error("mode must be 'raw' or 'hagrid'");
}

let frame = load();
if (flag("--mirror")) frame = mirrorCanonicalHand2DFrame(frame);
const sx = option("--sx");
const sy = option("--sy");
if (sx !== undefined || sy !== undefined) frame = scaleCanonicalHand2DFrame(frame, { sx: sx ?? 1, sy: sy ?? 1 });
console.log(hand2DDebugReport(frame));
