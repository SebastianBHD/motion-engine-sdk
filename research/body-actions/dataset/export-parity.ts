/**
 * TS side of the TS ⇄ Python Preprocessing V1 parity for Body Actions V1 (read-only on the dataset).
 *
 * For EVERY recording of the frozen manifests: the production adapter's canonical frames, windows =
 * all deterministic evaluation plans + 2 crop plans (random-looking but deterministic: trailing/leading missing,
 * stride phase 1), and for each the REAL normalizeBodyWindow output digested as CRC-32 of
 *   positions f32 LE ‖ mask f32 ‖ root f32 ‖ rootMask f32 ‖ [usable byte]
 * → <out>/parity_digests.jsonl.gz (plans included, so Python needs no plan logic of its own).
 * Also counts full evaluation windows whose buildBodyWindow (resample path) output differs from the direct
 * frame selection (the frozen Body Actions V1 semantics) — information only.
 * With --fixture a,b,…: writes tests/fixtures/body-actions/ntu-parity-windows.json with full expected arrays.
 *
 *   node research/shared/run-ts.mjs research/body-actions/dataset/export-parity.ts [--data d] [--out o] [--fixture stems]
 */
import { createWriteStream, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { isMainThread } from "node:worker_threads";
import { crc32, createGzip } from "node:zlib";
import type { CanonicalBodyFrame, CanonicalPoint } from "@/perception/canonical/types";
import { adaptNtuSequence, ntuCanonicalBodyFrames } from "../ntu/ntuAdapter";
import { parseNtuSkeleton } from "../ntu/ntuParser";
import { normalizeBodyWindow } from "@/perception/preprocessing/bodyNormalization";
import { buildBodyWindow } from "@/perception/windows";
import { runDatasetPool } from "../ntu/datasetPool";

const T = 30;
const STRIDE = 2;
const SPAN = 59;
const HOP = 5;
const SPLITS = ["train", "validation", "test"];

const missing = (): CanonicalBodyFrame => ({
  timestampMs: 0,
  sequenceId: "pad",
  joints: Array.from({ length: 15 }, (): CanonicalPoint => ({ position: { x: 0, y: 0, z: 0 }, confidence: 0, valid: false })),
  translation: { position: { x: 0, y: 0, z: 0 }, confidence: 0, valid: false },
  rejectedReason: "outsideRecording",
});

function evalPlans(n: number): number[][] {
  const ends: number[] = [];
  if (n < SPAN) ends.push(n - 1);
  else for (let e = n - 1; e - (SPAN - 1) >= 0; e -= HOP) ends.push(e);
  return ends.map((e) => Array.from({ length: T }, (_, i) => e - (T - 1 - i) * STRIDE).map((k) => (k >= 0 ? k : -1)));
}

/** Two deterministic crop plans per recording (phase 1, visible block not touching the end). */
function cropPlans(n: number, seed: number): number[][] {
  const out: number[][] = [];
  let s = seed;
  const next = (m: number) => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s % m;
  };
  for (let r = 0; r < 2; r++) {
    const phase = n >= 32 ? r : 0;
    const steps: number[] = [];
    for (let k = phase; k < n; k += STRIDE) steps.push(k);
    const v = 15 + next(Math.min(T, steps.length) - 15 + 1);
    const start = next(steps.length - v + 1);
    const offset = r === 0 ? next(T - v + 1) : 0; // second plan: block at the start, trailing missing
    out.push([...Array(offset).fill(-1), ...steps.slice(start, start + v), ...Array(T - v - offset).fill(-1)]);
  }
  return out;
}

function run(frames: CanonicalBodyFrame[], plan: number[]) {
  const w = plan.map((k) => (k >= 0 ? frames[k] : missing()));
  return normalizeBodyWindow(w);
}

function digest(o: ReturnType<typeof normalizeBodyWindow>): number {
  const parts = [o.positions, o.mask, o.root, o.rootMask].map((a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength));
  return crc32(Buffer.concat([...parts, Buffer.from([o.normalization.usable ? 1 : 0])]));
}

function job(text: string, fileName: string) {
  const seq = parseNtuSkeleton(text, fileName);
  const a = adaptNtuSequence(seq);
  if (a.status !== "selected") throw new Error(`${fileName}: not selected`);
  const frames = ntuCanonicalBodyFrames(a);
  const seed = crc32(Buffer.from(seq.meta.name));
  const plans = [...evalPlans(frames.length).map((p) => ({ kind: "eval", p })), ...cropPlans(frames.length, seed).map((p) => ({ kind: "crop", p }))];
  let resampleDiffers = 0;
  let fullEval = 0;
  const windows = plans.map(({ kind, p }) => {
    const o = run(frames, p);
    if (kind === "eval" && p[0] >= 0) {
      fullEval++;
      const b = buildBodyWindow(frames, 0, p[T - 1], { length: T, stride: STRIDE });
      if (!b || digest({ normalization: b.normalization, T, ...b.tensors } as ReturnType<typeof normalizeBodyWindow>) !== digest(o)) resampleDiffers++;
    }
    return { kind, plan: p, usable: o.normalization.usable, crc: digest(o) };
  });
  return { name: seq.meta.name, windows, fullEval, resampleDiffers };
}

function fixtureCase(frames: CanonicalBodyFrame[], plan: number[], label: string, recording: string) {
  const o = run(frames, plan);
  const n = o.normalization;
  return {
    recording, label, plan: plan.map((k) => (k >= 0 ? k : null)),
    expected: {
      usable: n.usable, reason: n.reason, scale: n.scale, scaleSampleCount: n.scaleSampleCount, yawEstimated: n.yawEstimated,
      yawCos: n.yawCos, yawSin: n.yawSin,
      // float32 little-endian bytes, base64 (exact and compact)
      ...Object.fromEntries((["positions", "mask", "root", "rootMask"] as const).map((k) => [k, Buffer.from(o[k].buffer, o[k].byteOffset, o[k].byteLength).toString("base64")])),
    },
  };
}

function arg(name: string, fallback: string) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : fallback;
}

async function main() {
  const dataDir = arg("data", "nturgb+d_skeletons");
  const out = arg("out", "tmp/ntu_investigation/body_actions");
  const fixture = arg("fixture", "");
  const names = SPLITS.flatMap((s) => readFileSync(`research/body-actions/manifests/${s}.txt`, "utf8").split("\n").filter(Boolean));
  if (fixture) {
    const cases: ReturnType<typeof fixtureCase>[] = [];
    for (const stem of fixture.split(",")) {
      const frames = ntuCanonicalBodyFrames(adaptNtuSequence(parseNtuSkeleton(readFileSync(path.join(dataDir, `${stem}.skeleton`), "latin1"), stem)));
      const ev = evalPlans(frames.length);
      const picks = [...new Set([0, Math.floor(ev.length / 2), ev.length - 1])].map((i) => ev[i]);
      picks.forEach((p, i) => cases.push(fixtureCase(frames, p, `eval-${i}`, stem)));
      cropPlans(frames.length, crc32(Buffer.from(stem))).forEach((p, i) => cases.push(fixtureCase(frames, p, `crop-${i}`, stem)));
    }
    const file = "tests/fixtures/body-actions/ntu-parity-windows.json";
    writeFileSync(file, JSON.stringify({ description: "TS Preprocessing V1 on real NTU windows (production adapter); inputs = the committed sample canonical export", cases }) + "\n");
    console.log(`wrote ${file}: ${cases.length} cases`);
    return;
  }
  mkdirSync(out, { recursive: true });
  const gz = createGzip();
  gz.pipe(createWriteStream(path.join(out, "parity_digests.jsonl.gz")));
  let windows = 0;
  let fullEval = 0;
  let differs = 0;
  const t0 = Date.now();
  await runDatasetPool(import.meta.url, job, () => names.map((n) => path.join(dataDir, `${n}.skeleton`)), (r: ReturnType<typeof job>) => {
    if ("__error" in r) throw new Error(String((r as unknown as { __error: string }).__error));
    gz.write(JSON.stringify(r) + "\n");
    windows += r.windows.length;
    fullEval += r.fullEval;
    differs += r.resampleDiffers;
  });
  gz.end();
  console.log(`${names.length} recordings, ${windows} windows digested in ${((Date.now() - t0) / 1000).toFixed(1)} s; ` +
    `full eval windows where buildBodyWindow (resample path) differs from direct selection: ${differs} of ${fullEval}`);
}

if (isMainThread) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
} else {
  void runDatasetPool(import.meta.url, job, () => [], () => {});
}
