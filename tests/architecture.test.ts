/**
 * Enforces the dependency rules of the project (spec §3, §25, §36) by
 * scanning the source tree. If one of these fails, the architecture — not the
 * test — is what needs fixing.
 */
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const SRC = path.join(__dirname, "../src");

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const full = path.join(dir, name);
    if (statSync(full).isDirectory()) return files(full);
    return /\.(ts|tsx)$/.test(name) && !/\.test\.ts$/.test(name) ? [full] : [];
  });
}

const all = files(SRC).map((file) => ({
  file: path.relative(SRC, file).split(path.sep).join("/"),
  source: readFileSync(file, "utf8"),
}));

const importsOf = (source: string) =>
  [...source.matchAll(/(?:import|export)[^'"]*?from\s+["']([^"']+)["']|import\(\s*["']([^"']+)["']\s*\)/g)].map(
    (m) => m[1] ?? m[2],
  );

const inDir = (dir: string) => all.filter((f) => f.file.startsWith(dir));

// perception/: the frozen, deterministic contract (canonical representations, temporal grid, preprocessing, live
// adapters, model contracts) vs the observer runtimes that schedule inference (workers, clocks, TrackingMode).
const PERCEPTION_OBSERVERS = ["perception/bodyActions/runtime/", "perception/bodyActions/diagnostics/", "perception/handGestures/runtime/"];
// Body diagnostic measurements that read only the contract (mirrored in Python) — held to the contract rules.
const CONTRACT_DIAGNOSTICS = ["perception/bodyActions/diagnostics/bodyMotion.ts", "perception/bodyActions/diagnostics/tensorHash.ts"];
const perceptionContract = () => inDir("perception/").filter((f) => !PERCEPTION_OBSERVERS.some((d) => f.file.startsWith(d)) || CONTRACT_DIAGNOSTICS.includes(f.file));

const violations = (set: typeof all, forbidden: RegExp) =>
  set.flatMap((f) => importsOf(f.source).filter((i) => forbidden.test(i)).map((i) => `${f.file} → ${i}`));

describe("architecture boundaries", () => {
  it("only tracking/mediapipe imports @mediapipe/*", () => {
    const outside = all.filter((f) => !f.file.startsWith("tracking/mediapipe/"));
    expect(violations(outside, /^@mediapipe\//)).toEqual([]);
  });

  it("only the composition root knows the MediaPipe tracker implementation exists", () => {
    const outside = all.filter((f) => !f.file.startsWith("tracking/mediapipe/") && f.file !== "runtime/composition.ts");
    expect(violations(outside, /tracking\/mediapipe/)).toEqual([]);
  });

  it("the motion domain imports no MediaPipe, three.js, React or tracker implementation", () => {
    expect(violations(inDir("motion/"), /^@mediapipe|^three|^@react-three|^react|^next|tracking\/mediapipe/)).toEqual([]);
  });

  it("MotionFrame type files import only other domain types / math types", () => {
    const typeFiles = inDir("motion/types/").filter((f) => f.file !== "motion/types/MotionObservation.ts");
    expect(typeFiles.length).toBeGreaterThan(0);
    expect(violations(typeFiles, /^(?!\.\/|@\/math\/types$).*/)).toEqual([]);
  });

  it("MotionObservation may additionally use ONLY the tracker-agnostic contract types", () => {
    const obs = inDir("motion/types/MotionObservation.ts");
    expect(obs).toHaveLength(1);
    expect(violations(obs, /^(?!\.\/|@\/math\/types$|@\/tracking\/types\/RawTrackingFrame$).*/)).toEqual([]);
  });

  it("the tracking layer never imports rendering, UI, puppet or smoothing code", () => {
    expect(violations(inDir("tracking/"), /^three|^@react-three|^react|^next|puppet\/|overlay\/|components\/|smoothing\//)).toEqual([]);
  });

  // The learned hand-gesture model's frozen label table is the single, explicit exception: it names classes,
  // it never recognises them (no logic, no imports). Every other file stays free of gesture vocabulary.
  const GESTURE_LABEL_TABLE = "perception/handGestures/model/contract.ts";

  it("no gesture/action classification vocabulary appears in code (comments excluded)", () => {
    const code = (src: string) => src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
    // Whole identifiers only: the public TYPE names BodyActionLabel / HandGestureLabel are fine, a variable named
    // gestureLabel / actionLabel (hand-written recognition) is not.
    const re = /thumbs?[_-]?(up|down)|middle[_-]?finger|victory|peace[_-]?sign|\bhorns\b|shaka|isFist|isOpenPalm|\bgestureLabel\b|\bactionLabel\b|classify\(/i;
    expect(all.filter((f) => f.file !== GESTURE_LABEL_TABLE && re.test(code(f.source))).map((f) => f.file)).toEqual([]);
  });

  it("the hand-gesture label table is pure data: no imports, no comparisons or branching on labels", () => {
    const table = all.filter((f) => f.file === GESTURE_LABEL_TABLE);
    expect(table).toHaveLength(1);
    expect(importsOf(table[0].source)).toEqual([]);
    const body = table[0].source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
    expect(body).not.toMatch(/\bif\b|\bswitch\b|\bcase\b|===|!==|==|\?|\bfunction\b|\bclass\b|hagrid/i);
  });

  it("nothing outside tracking/mediapipe mentions MediaPipe landmark-index tables", () => {
    const outside = all.filter((f) => !f.file.startsWith("tracking/mediapipe/"));
    const hits = outside.filter((f) => /MP_POSE_INDEX|MP_HAND_INDEX|landmarks\s*\[\s*\d+\s*\]/.test(f.source));
    expect(hits.map((f) => f.file)).toEqual([]);
  });

  it("math and tracking contracts are framework-free", () => {
    expect(violations([...inDir("math/"), ...inDir("tracking/types/")], /^three|^react|^@mediapipe|^next/)).toEqual([]);
  });

  it("no predefined-animation or gesture-classification shortcuts exist", () => {
    const hits = all.filter((f) =>
      /AnimationMixer|clipAction|AnimationClip|playAnimation|thumbs_up|gesture\s*===\s*["'`]/.test(f.source)
      || (f.file !== GESTURE_LABEL_TABLE && /middle_finger/.test(f.source)),
    );
    expect(hits.map((f) => f.file)).toEqual([]);
  });

  // --- Perception contract (canonical representations, preprocessing, model contracts) -------------
  const code = (src: string) => src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");

  it("the perception contract imports no UI, renderer, puppet, smoothing, app runtime or tracker implementation", () => {
    expect(perceptionContract().length).toBeGreaterThan(30);
    expect(
      violations(
        perceptionContract(),
        /^@mediapipe|^three|^@react-three|^react|^next|puppet\/|overlay\/|components\/|smoothing\/|MotionPipeline|^@\/runtime\/|tracking\/mediapipe/,
      ),
    ).toEqual([]);
  });

  it("only the live adapters (and the live buffer) know the runtime domain; the rest is source-independent", () => {
    const neutral = perceptionContract().filter((f) => !f.file.startsWith("perception/adapters/"));
    expect(violations(neutral, /^@\/(?!math\/types$)/)).toEqual([]);
    const adapters = inDir("perception/adapters/");
    expect(adapters).toHaveLength(4);
    expect(violations(adapters, /^@\/(?!math\/types$|motion\/types$|tracking\/types\/RawTrackingFrame$)/)).toEqual([]);
  });

  it("the perception branch never consumes MotionFrame (smoothed puppet data)", () => {
    expect(inDir("perception/").filter((f) => /\bMotionFrame\b/.test(code(f.source))).map((f) => f.file)).toEqual([]);
  });

  it("the perception contract is deterministic: no randomness, no clocks", () => {
    const hits = perceptionContract().filter((f) => /Math\.random|Date\.now|performance\.now|crypto\./.test(code(f.source)));
    expect(hits.map((f) => f.file)).toEqual([]);
  });

  const INFERENCE_MODULES = ["perception/bodyActions/", "perception/handGestures/"];
  it("model inference stays in its observer modules (body actions, hand gestures)", () => {
    const hits = all.filter((f) => !INFERENCE_MODULES.some((d) => f.file.startsWith(d))
      && /onnxruntime|@tensorflow|InferenceSession|\bpredict\(|softmax/i.test(code(f.source)));
    expect(hits.map((f) => f.file)).toEqual([]);
  });

  it("diagnostic tooling is never imported by frozen preprocessing or model-contract code", () => {
    const FROZEN_DIRS = ["perception/canonical/", "perception/temporal/", "perception/preprocessing/", "perception/adapters/", "perception/bodyActions/model/", "perception/handGestures/model/"];
    const FROZEN_FILES = ["perception/windows.ts", "perception/tensors.ts", "perception/constants.ts", "perception/versions.ts", "perception/compatibility.ts"];
    const frozen = all.filter((f) => FROZEN_DIRS.some((d) => f.file.startsWith(d)) || FROZEN_FILES.includes(f.file));
    expect(frozen.length).toBeGreaterThan(20);
    expect(violations(frozen, /diagnostics\/|diagnosticEvents|DiagnosticRecorder/)).toEqual([]);
    // Diagnostics read contract types/constants only (never runtime, UI or inference code).
    const contractDiagnostics = all.filter((f) => CONTRACT_DIAGNOSTICS.includes(f.file));
    expect(contractDiagnostics).toHaveLength(2);
    expect(violations(contractDiagnostics, /^(?!\.\.\/\.\.\/canonical\/canonicalBodySpec$|\.\.\/\.\.\/constants$).*/)).toEqual([]);
  });

  it("the Body Readiness Gate reads only the canonical body contract (never preprocessing, tensors or the model)", () => {
    const gate = inDir("perception/bodyActions/runtime/bodyReadiness.ts");
    expect(gate).toHaveLength(1);
    expect(violations(gate, /^(?!@\/perception\/canonical\/canonicalBodySpec$|@\/perception\/canonical\/types$).*/)).toEqual([]);
  });

  it("Hands, tracking and ML contracts never depend on the TrackingMode, capabilities or Body readiness", () => {
    const isolated = [...inDir("perception/handGestures/"), ...perceptionContract(), ...inDir("tracking/")];
    expect(violations(isolated, /trackingMode|TrackingModeStore|runtime\/capabilities|bodyReadiness|BodyActionRuntime/)).toEqual([]);
    // The motion domain may know the TrackingMode vocabulary, never Body readiness or the Body runtime.
    expect(violations(inDir("motion/"), /bodyActions|runtime\/capabilities|TrackingModeStore/)).toEqual([]);
  });

  it("ONE tracking-mode concept: no CaptureMode / Focus / ViewPreset / RetargetScope state remains", () => {
    const legacy = /\bCaptureMode\b|captureMode|capture_mode|CAPTURE_MODE|\bViewPreset\b|\bRetargetScope\b|focusMode|SCOPE_FOR_VIEW|settings\.view\b|Focus \(camera/;
    expect(all.filter((f) => legacy.test(code(f.source))).map((f) => f.file)).toEqual([]);
    expect(all.filter((f) => /export type \w*Mode\s*=\s*\(?typeof\s+\w*MODES/.test(f.source)).map((f) => f.file)).toEqual(["motion/trackingMode.ts"]);
  });

  it("the hand gesture runtime feeds the PRODUCTION 2D adapter + R1 vector and never re-standardizes it", () => {
    const rt = all.find((f) => f.file === "perception/handGestures/runtime/HandGestureRuntime.ts")!;
    expect(rt.source).toMatch(/import \{ canonicalHand2DFromRawFrame \} from "@\/perception\/adapters\/runtimeHand2DAdapter"/);
    expect(rt.source).toMatch(/import \{[^}]*\bbuildHandGestureStaticFeatures\b[^}]*\} from "@\/perception\/handGestures\/model\/hand2DFeatures"/);
    // every batch row is a production R1 vector of a CanonicalHand2D frame; nothing edits features afterwards
    expect(code(rt.source)).toMatch(/import \{ canonicalHand2DFrame/);
    expect(code(rt.source)).toMatch(/buildHandGestureStaticFeatures\(f\)\.features/);
    expect(code(rt.source)).toMatch(/batch\.set\(h\.features, i \* HAND_GESTURE_FEATURE_SIZE\)/);
    expect(code(rt.source)).toMatch(/backend\.run\(batch, hypotheses\.length\)/);
    expect(code(rt.source)).not.toMatch(/features\s*\[[^\]]+\]\s*=(?!=)|\.features\.fill\(|features\.set\(/);
    const hand = [...inDir("perception/handGestures/")];
    expect(hand.filter((f) => /\.normalization\b|\bmean\s*\[|\bstd\s*\[|invStd|inv_std|standardi[sz]e\(/i.test(code(f.source))).map((f) => f.file)).toEqual([]);
    expect(violations(hand, /motion\/|smoothing|puppet|MotionFrame|MotionObservation|handNormalization$|runtimeHandAdapter$|adapters\/hagrid/)).toEqual([]);
  });

  // --- Hand-gesture 2D branch ----------------------------------------------------------
  const hand2DNeutral = () => [
    ...inDir("perception/canonical/canonicalHand2D"),
    ...inDir("perception/handGestures/model/hand2D"),
  ];

  it("the CanonicalHand2D / R1 / feature modules are source-neutral (no tracker, dataset, motion or 3D-hand code)", () => {
    const files = hand2DNeutral();
    expect(files.map((f) => f.file).sort()).toEqual([
      "perception/canonical/canonicalHand2D.ts",
      "perception/handGestures/model/hand2DFeatures.ts",
      "perception/handGestures/model/hand2DNormalization.ts",
    ]);
    expect(violations(files, /^@\/(?!math\/types$)|adapters\/|\/handNormalization$|runtimeHandAdapter|canonical\/types$|motion|tracking|^node:/)).toEqual([]);
    expect(files.filter((f) => /mediapipe|hagrid|RawTrackingFrame|MotionObservation|\bworld\b/i.test(code(f.source))).map((f) => f.file)).toEqual([]);
  });

  it("the runtime 2D adapter reads only RawTrackingFrame image keypoints (no side, world, quality, mirror or 3D path)", () => {
    const adapter = inDir("perception/adapters/runtimeHand2DAdapter.ts");
    expect(adapter).toHaveLength(1);
    expect(violations(adapter, /^(?!@\/tracking\/types\/RawTrackingFrame$|\.\.\/canonical\/canonicalHand2D$|\.\.\/canonical\/canonicalHandSpec$).*/)).toEqual([]);
    expect(code(adapter[0].source)).not.toMatch(/\.world\b|\.side\b|classifierSide|\.confidence\b|\.quality\b|\.track\b|\.detection\b|MotionObservation|MotionFrame|mirror|\bz\b/i);
    expect(code(adapter[0].source)).toMatch(/\.image\b/);
  });

  it("the 3D hand path never depends on the 2D gesture branch", () => {
    const threeD = [...inDir("perception/preprocessing/handNormalization.ts"), ...inDir("perception/adapters/runtimeHandAdapter.ts"), ...inDir("perception/canonical/types.ts")];
    expect(threeD).toHaveLength(3);
    expect(violations(threeD, /Hand2D|hagrid/i)).toEqual([]);
  });

  it("no network egress APIs in the runtime pipeline (frames never leave the browser)", () => {
    const LOADERS = ["perception/bodyActions/runtime/OnnxBodyActionBackend.ts", "perception/handGestures/runtime/OnnxHandGestureBackend.ts"];
    const hits = all.filter((f) => !LOADERS.includes(f.file) && /\bfetch\(|XMLHttpRequest|sendBeacon|WebSocket\(/.test(f.source));
    expect(hits.map((f) => f.file)).toEqual([]);
    for (const file of LOADERS) {
      const loader = all.find((f) => f.file === file)!.source;
      // exactly one fetch: the model metadata, from the URL the engine resolved from the app's asset base URL
      expect(loader.match(/\bfetch\(/g)).toHaveLength(1);
      expect(loader).toMatch(/fetch\(url, \{ signal: AbortSignal\.timeout\(30_000\) \}\)/);
      expect(loader).not.toMatch(/XMLHttpRequest|sendBeacon|WebSocket\(/);
    }
    for (const worker of ["body-action.worker.mjs", "hand-gesture.worker.mjs"]) {
      const source = readFileSync(path.join(__dirname, "../workers", worker), "utf8");
      expect(source.match(/\bfetch\(/g)).toEqual(["fetch("]);
      expect(source).toContain("fetch(data.modelUrl)");
      expect(source).not.toMatch(/XMLHttpRequest|sendBeacon|WebSocket\(|importScripts|from "\//);
    }
  });

  it("every runtime asset URL goes through the asset resolver (no hard-coded root asset paths)", () => {
    const ROOT_ASSET = /["'`]\/(mediapipe|onnxruntime|models|workers)\/|["'`]\/[\w-]+\.worker\.mjs/;
    expect(all.filter((f) => ROOT_ASSET.test(code(f.source))).map((f) => f.file)).toEqual([]);
  });

  // --- SDK boundaries ------------------------------------------------------------------------------------------
  it("the SDK never imports React, Next.js, Three.js or any UI framework", () => {
    expect(violations(all, /^react($|\/|-dom)|^next($|\/)|^three($|\/)|^@react-three\/|^vue|^svelte|^@angular\//)).toEqual([]);
  });

  it("perception (model code) never imports the consumer-facing output stage or the engine", () => {
    expect(violations(inDir("perception/"), /(^|\/)output\/|(^|\/)engine\/|^@\/(output|engine|debug)(\/|$)/)).toEqual([]);
    // tracking and motion feed perception: they must not depend on it, nor on the public output
    expect(violations([...inDir("tracking/"), ...inDir("motion/")], /perception\/|(^|\/)output\/|(^|\/)engine\//)).toEqual([]);
  });

  it("the public contract modules expose only SDK-owned types (no MediaPipe, ONNX Runtime, raw tracking or tensors)", () => {
    const PUBLIC = ["index.ts", "engine/types.ts", "engine/errors.ts", "output/types.ts", "output/viewport.ts", "debug/index.ts", "debug/drawTracking.ts"];
    const files = all.filter((f) => PUBLIC.includes(f.file));
    expect(files).toHaveLength(PUBLIC.length);
    const allowed = /^(\.\/|\.\.\/)(engine\/(MotionEngine|errors|assets|types)|output\/(viewport|types)|perception\/bodyActions\/model\/labels|perception\/handGestures\/model\/contract|debug\/drawTracking|errors|types|viewport|drawTracking|MotionEngine|assets)$|^@\/(motion\/trackingMode|perception\/bodyActions\/model\/labels|perception\/handGestures\/model\/contract|output\/types|output\/viewport)$/;
    const bad = files.flatMap((f) => importsOf(f.source).filter((i) => !allowed.test(i)).map((i) => `${f.file} → ${i}`));
    expect(bad).toEqual([]);
    expect(files.filter((f) => /onnxruntime|@mediapipe|RawTrackingFrame|MotionObservation|Canonical\w*Frame|Float32Array/.test(code(f.source))).map((f) => f.file)).toEqual([]);
  });

  it("the debug helper consumes only the public TrackingFrame", () => {
    expect(violations(inDir("debug/"), /^(?!\.\.\/output\/(types|viewport)$|\.\/drawTracking$).*/)).toEqual([]);
  });

  it("no application-specific behaviour or research tooling lives in this repository", () => {
    const appWords = /puppet|retarget|mannequin|characterById|CharacterRig|\bglb\b|\bvrm\b|netflix|spell|DeveloperConsole|useState|useEffect/i;
    expect(all.filter((f) => appWords.test(code(f.source))).map((f) => f.file)).toEqual([]);
    expect(existsSync(path.join(__dirname, "../research"))).toBe(false);
    expect(existsSync(path.join(__dirname, "../src/components"))).toBe(false);
  });
});
