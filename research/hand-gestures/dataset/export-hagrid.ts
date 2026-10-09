// Hand Gestures V1: HaGRID manifest + static F = 92 feature export (single process, streaming, read-only input).
//
//   node research/shared/run-ts.mjs research/hand-gestures/dataset/export-hagrid.ts [annotationsRoot] [outDir] [--multiple 1] [--seed 20261004] [--max-rss-mb 2048]
//
// Defaults: annotations → artifacts/hand-gestures-v1. Spec: research/hand-gestures/docs/hand-gestures-v1-dataset.md.
import { existsSync, mkdirSync, readdirSync, realpathSync } from "node:fs";
import path from "node:path";
import { buildHandGesturesV1 } from "./hagridV1Builder";
import { writeHandGesturesV1Artifact } from "./hagridV1Writer";
import { DEFAULT_NO_GESTURE_SAMPLING, type NoGestureSamplingConfig } from "./noGestureSampler";

const args = process.argv.slice(2);
const opt = (name: string) => {
  const i = args.indexOf(name);
  return i >= 0 ? Number(args[i + 1]) : undefined;
};
const positional = args.filter((a, i) => !a.startsWith("--") && !(i > 0 && args[i - 1].startsWith("--")));
const [root = "annotations", outDir = "artifacts/hand-gestures-v1"] = positional;

const realRoot = realpathSync(root);
mkdirSync(outDir, { recursive: true });
const realOut = realpathSync(outDir);
if (realOut === realRoot || realOut.startsWith(realRoot + path.sep)) throw new Error("outDir must not be inside the read-only annotations root");
if (existsSync(outDir) && readdirSync(outDir).length > 0) console.warn(`note: ${outDir} is not empty; files are overwritten`);

const multiple = opt("--multiple");
const seed = opt("--seed");
const sampling: NoGestureSamplingConfig = {
  ...DEFAULT_NO_GESTURE_SAMPLING,
  ...(seed !== undefined ? { seed } : {}),
  ...(multiple !== undefined ? { budget: { kind: "gestureMedianMultiple", multiple } } : {}),
};
const t0 = Date.now();
const result = buildHandGesturesV1(root, { sampling, maxRssMb: opt("--max-rss-mb") ?? 2048, log: (m) => console.log(m) });
const built = Date.now();
const artifact = writeHandGesturesV1Artifact(result, outDir, sampling, { sourceRoot: root });
const peak = process.resourceUsage().maxRSS / 1024;
console.log(JSON.stringify(result.report.totals));
console.log(`build ${((built - t0) / 1000).toFixed(1)} s, write ${((Date.now() - built) / 1000).toFixed(1)} s, peak RSS ${peak.toFixed(0)} MiB`);
console.log(`files: ${Object.entries(artifact.files).map(([f, v]) => `${f} ${(v.bytes / 2 ** 20).toFixed(1)} MiB`).join(", ")}`);
