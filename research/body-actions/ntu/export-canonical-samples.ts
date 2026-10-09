/**
 * Visual sanity check, step 1: run the PRODUCTION adapter on a few representative recordings
 * and export their CanonicalBody frames (small JSON) for research/body-actions/ntu/plot_canonical_samples.py.
 *
 *   node research/shared/run-ts.mjs research/body-actions/ntu/export-canonical-samples.ts [dataDir] [outDir]
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { CANONICAL_BODY_JOINTS, CANONICAL_BODY_PARENTS } from "@/perception/canonical/canonicalBodySpec";
import { adaptNtuSequence } from "./ntuAdapter";
import { parseNtuSkeleton } from "./ntuParser";

const [dataDir = "nturgb+d_skeletons", outDir = "tmp/ntu_investigation/visual"] = process.argv.slice(2);

// stem → what to look for (action names from the NTU paper, for the human reviewer only)
const SAMPLES: Record<string, string> = {
  S001C003P001R001A023: "hand waving, frontal camera: a raised hand oscillating",
  S001C003P001R001A027: "jump up, frontal camera: whole body rises and lands",
  S001C003P001R001A024: "kicking something, frontal camera: one leg swings forward (+Z)",
  S001C001P001R001A038: "salute, ±30° camera: one hand to the forehead",
  S001C002P001R001A038: "salute, side (~50°) camera",
  S001C001P002R001A031: "single-person action with a persistent Kinect ghost: the performer must be the one drawn",
  S001C001P002R002A017: "within-track Kinect glitch: shoulderCenter jumps > 0.5 m around frames 38–40 and 50–52",
};

mkdirSync(outDir, { recursive: true });
const out = {
  joints: CANONICAL_BODY_JOINTS,
  parents: CANONICAL_BODY_PARENTS,
  sequences: Object.entries(SAMPLES).map(([stem, note]) => {
    const a = adaptNtuSequence(parseNtuSkeleton(readFileSync(path.join(dataDir, `${stem}.skeleton`), "latin1"), stem));
    return {
      stem,
      note,
      status: a.status,
      selection: {
        bodyId: a.selection.bodyId,
        basis: a.selection.basis,
        candidates: a.selection.candidates.map((c) => ({
          bodyId: c.features.bodyId,
          height: +c.features.height.toFixed(3),
          aspect: +(c.features.width / c.features.height).toFixed(3),
          plausible: c.rejectedBecause.length === 0,
          personLike: c.personLike,
        })),
      },
      frames: a.frames.map((f) => ({
        i: f.frameIndex,
        reason: f.rejectionReason,
        j: f.body ? f.body.joints.map((p) => (p.valid ? [+p.position.x.toFixed(4), +p.position.y.toFixed(4), +p.position.z.toFixed(4), p.confidence] : null)) : null,
      })),
    };
  }),
};
writeFileSync(path.join(outDir, "samples.json"), JSON.stringify(out));
console.log(`wrote ${out.sequences.length} sequences to ${path.join(outDir, "samples.json")}`);
