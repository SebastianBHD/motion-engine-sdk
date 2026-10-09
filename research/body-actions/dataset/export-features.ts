/**
 * Body Actions V1 design — compact per-recording features for NON-neural checks
 * (distinguishability via nearest class centroid; temporal aliasing risk). Read-only.
 *
 *  - F: complete selected sequence resampled to 20 steps (existing resampler), normalized by
 *    UNCHANGED Preprocessing V1 → positions [20,15,3] + root [20,3] (masked entries 0).
 *  - hf: wrist/ankle trajectory energy above 7.5 Hz (Nyquist of a stride-2 / 15 Hz model rate), POOLED over
 *    the 12 axes (so moving joints dominate, not the jitter of still ones) + its RMS in mm.
 *
 * Output: <out>/features.f32 (rows × 960 float32) + <out>/features.index.json.
 *   node research/shared/run-ts.mjs research/body-actions/dataset/export-features.ts [dataDir] [outDir]
 */
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { BODY_JOINT_INDEX as J } from "@/perception/canonical/canonicalBodySpec";
import { MAX_INTERPOLATION_GAP_MS } from "@/perception/constants";
import { adaptNtuSequence, ntuCanonicalBodyFrames } from "../ntu/ntuAdapter";
import { parseNtuSkeleton } from "../ntu/ntuParser";
import { normalizeBodyWindow } from "@/perception/preprocessing/bodyNormalization";
import { resampleBodyFrames } from "@/perception/temporal/resampler";
import { listSkeletonFiles, runDatasetPool } from "../ntu/datasetPool";
import { CANDIDATE_ACTIONS } from "./candidates";

const [dataDir = "nturgb+d_skeletons", outDir = "tmp/ntu_investigation/body_actions"] = process.argv.slice(2);
const T = 20;
const DIM = T * 15 * 3 + T * 3;

/** [total, above cutHz] energy of a 30 Hz series (DFT, mean removed). */
function hfEnergy(x: number[], cutHz: number): [number, number] {
  const n = x.length;
  const mean = x.reduce((a, b) => a + b, 0) / n;
  let total = 0;
  let high = 0;
  for (let k = 1; k <= n >> 1; k++) {
    let re = 0;
    let im = 0;
    for (let t = 0; t < n; t++) {
      const a = (2 * Math.PI * k * t) / n;
      re += (x[t] - mean) * Math.cos(a);
      im -= (x[t] - mean) * Math.sin(a);
    }
    const e = re * re + im * im;
    total += e;
    if ((k * 30) / n > cutHz) high += e;
  }
  return [total, high];
}

type Out = { name: string; A: number; P: number; C: number; R: number; frames: number; features: number[] | null; hf: [number, number | null] | null };

void (async () => {
  const rows: Out[] = [];
  let started = false;
  await runDatasetPool<Out | null>(
    import.meta.url,
    (text, fileName) => {
      const seq = parseNtuSkeleton(text, fileName);
      if (!CANDIDATE_ACTIONS.includes(seq.meta.action)) return null;
      const a = adaptNtuSequence(seq);
      const m = seq.meta;
      const base = { name: m.name, A: m.action, P: m.performer, C: m.camera, R: m.replication, frames: seq.frames.length };
      if (a.status !== "selected") return { ...base, features: null, hf: null };
      const frames = ntuCanonicalBodyFrames(a);
      const t0 = frames[0].timestampMs;
      const t1 = frames[frames.length - 1].timestampMs;
      const times = Array.from({ length: T }, (_, i) => t0 + ((t1 - t0) * i) / (T - 1));
      const w = normalizeBodyWindow(resampleBodyFrames(frames, times, MAX_INTERPOLATION_GAP_MS));
      const features = w.normalization.usable ? [...Array.from(w.positions), ...Array.from(w.root)].map((v) => Math.round(v * 1e4) / 1e4) : null;
      // aliasing risk on the source 30 Hz data: wrists and ankles, x/y/z, observed frames only
      let total = 0;
      let high = 0;
      let n = 0;
      for (const j of [J.leftWrist, J.rightWrist, J.leftAnkle, J.rightAnkle]) {
        for (const c of ["x", "y", "z"] as const) {
          const s = frames.map((f) => (f.joints[j].valid ? f.joints[j].position[c] : Number.NaN));
          if (s.some((v) => Number.isNaN(v))) continue;
          const [t, h] = hfEnergy(s, 7.5);
          total += t;
          high += h;
          n++;
        }
      }
      // Parseval: Σ|X_k|² over k=1..N/2 ≈ N/2 · mean-square → RMS of the >7.5 Hz part, per axis, in mm
      const hfRmsMm = n ? 1000 * Math.sqrt((2 * high) / (frames.length * frames.length) / n) : null;
      return { ...base, features, hf: total > 0 ? [high / total, hfRmsMm] : null };
    },
    () => {
      started = true;
      return listSkeletonFiles(dataDir).filter((f) => CANDIDATE_ACTIONS.includes(Number(/A(\d{3})\.skeleton$/.exec(f)![1])));
    },
    (r) => {
      if (r && !("__error" in r)) rows.push(r);
    },
  );
  if (!started) return;
  rows.sort((a, b) => (a.name < b.name ? -1 : 1));
  const withF = rows.filter((r) => r.features);
  const buf = new Float32Array(withF.length * DIM);
  withF.forEach((r, i) => buf.set(r.features!, i * DIM));
  mkdirSync(outDir, { recursive: true });
  writeFileSync(path.join(outDir, "features.f32"), Buffer.from(buf.buffer));
  writeFileSync(
    path.join(outDir, "features.index.json"),
    JSON.stringify({ T, dim: DIM, rows: withF.map(({ features, ...rest }) => rest), hfAll: rows.map((r) => [r.name, r.A, r.hf]) }),
  );
  console.log(`features: ${withF.length} rows × ${DIM}`);
})();
