/**
 * Evidence for the body-selection thresholds: parses EVERY file with the production
 * parser and writes the production track features (ntuBodyTracks.ts) of every body
 * track to <out>/tracks.csv.gz. Read-only.
 *
 *   node research/shared/run-ts.mjs research/body-actions/ntu/dump-track-features.ts [dataDir] [outDir] [limit]
 */
import { createWriteStream, mkdirSync } from "node:fs";
import path from "node:path";
import { createGzip } from "node:zlib";
import { buildNtuBodyTracks, ntuTrackFeatures, type NtuTrackFeatures } from "./ntuBodyTracks";
import { parseNtuSkeleton } from "./ntuParser";
import { listSkeletonFiles, runDatasetPool } from "./datasetPool";

const [dataDir = "nturgb+d_skeletons", outDir = "tmp/ntu_investigation", limit = "0"] = process.argv.slice(2);

type Result = { name: string; action: number; frames: number; tracks: NtuTrackFeatures[] } | { __error: string };

const COLS: (keyof NtuTrackFeatures)[] = [
  "bodyId", "firstFrame", "lastFrame", "frames", "trackedRecords", "trackedJointFraction", "observedJoints",
  "height", "width", "torso", "shoulderWidth", "depth", "uprightFraction", "motion",
];
const fmt = (v: unknown) => (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : String(v));

let gz: ReturnType<typeof createGzip> | null = null;
let t0 = 0;
const errors: string[] = [];

void runDatasetPool<Result>(
  import.meta.url,
  (text, fileName) => {
    const seq = parseNtuSkeleton(text, fileName);
    return {
      name: seq.meta.name,
      action: seq.meta.action,
      frames: seq.frames.length,
      tracks: buildNtuBodyTracks(seq).map(ntuTrackFeatures),
    };
  },
  () => {
    mkdirSync(outDir, { recursive: true });
    gz = createGzip();
    gz.pipe(createWriteStream(path.join(outDir, "tracks.csv.gz")));
    gz.write(["file", "action", "seqFrames", "trackCount", ...COLS].join(",") + "\n");
    t0 = Date.now();
    return listSkeletonFiles(dataDir, Number(limit));
  },
  (r, file, done, total) => {
    if ("__error" in r) {
      errors.push(`${path.basename(file)}: ${r.__error}`);
    } else {
      for (const t of r.tracks) {
        gz!.write([r.name, r.action, r.frames, r.tracks.length, ...COLS.map((c) => fmt(t[c]))].join(",") + "\n");
      }
    }
    if (done % 5000 === 0 || done === total) console.log(`${done}/${total} files ${((Date.now() - t0) / 1000).toFixed(0)}s`);
  },
).then(() => {
  if (!gz) return;
  gz.end();
  console.log(`parse errors: ${errors.length}`, errors.slice(0, 5));
});
