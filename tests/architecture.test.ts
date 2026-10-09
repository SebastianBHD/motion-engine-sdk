/**
 * Enforces the dependency rules of the project (spec §3, §25, §36) by
 * scanning the source tree. If one of these fails, the architecture — not the
 * test — is what needs fixing.
 */
import { readdirSync, readFileSync, statSync } from "node:fs";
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

// Historical training / dataset tooling (research/). Paths are relative to the repository root.
const ROOT = path.join(__dirname, "..");
const research = files(path.join(ROOT, "research")).map((file) => ({
  file: path.relative(ROOT, file).split(path.sep).join("/"),
  source: readFileSync(file, "utf8"),
}));
const inResearch = (dir: string) => research.filter((f) => f.file.startsWith(dir));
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
    const re = /thumbs?[_-]?(up|down)|middle[_-]?finger|victory|peace[_-]?sign|\bhorns\b|shaka|isFist|isOpenPalm|gestureLabel|actionLabel|classify\(/i;
    expect(all.filter((f) => f.file !== GESTURE_LABEL_TABLE && re.test(code(f.source))).map((f) => f.file)).toEqual([]);
  });

  it("the hand-gesture label table is pure data: no imports, no comparisons or branching on labels", () => {
    const table = all.filter((f) => f.file === GESTURE_LABEL_TABLE);
    expect(table).toHaveLength(1);
    expect(importsOf(table[0].source)).toEqual([]);
    const body = table[0].source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
    expect(body).not.toMatch(/\bif\b|\bswitch\b|\bcase\b|===|!==|==|\?|\bfunction\b|\bclass\b|hagrid/i);
  });

  it("retargeting is pure: no three.js, React or tracker imports", () => {
    expect(violations(inDir("puppet/retargeting/"), /^three|^@react-three|^react|^@mediapipe|tracking\//)).toEqual([]);
  });

  it("the rig abstraction is renderer-independent (only the GLTF adapter touches three.js)", () => {
    const rig = inDir("puppet/rig/").filter((f) => f.file !== "puppet/rig/GLTFHumanoidRigAdapter.ts");
    expect(violations(rig, /^three|^@react-three|^react/)).toEqual([]);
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
      /AnimationMixer|clipAction|AnimationClip|playAnimation|thumbs_up|gesture\s*===/.test(f.source)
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
    const isolated = [...inDir("perception/handGestures/"), ...perceptionContract(), ...inDir("tracking/"), ...inDir("components/diagnostics/HandModelTab")];
    expect(violations(isolated, /trackingMode|TrackingModeStore|runtime\/capabilities|bodyReadiness|BodyActionRuntime/)).toEqual([]);
    // Puppet / motion may know the TrackingMode vocabulary, never Body readiness or the Body runtime.
    expect(violations([...inDir("puppet/"), ...inDir("motion/")], /bodyActions|runtime\/capabilities|TrackingModeStore/)).toEqual([]);
  });

  it("ONE tracking-mode concept: no CaptureMode / Focus / ViewPreset / RetargetScope state remains", () => {
    const legacy = /\bCaptureMode\b|captureMode|capture_mode|CAPTURE_MODE|\bViewPreset\b|\bRetargetScope\b|focusMode|SCOPE_FOR_VIEW|settings\.view\b|Focus \(camera/;
    // The single exception: the read-only upgrader of v2 diagnostic recordings, which named the field captureMode.
    const LEGACY_READER = "perception/bodyActions/diagnostics/recording.ts";
    expect(all.filter((f) => f.file !== LEGACY_READER && legacy.test(code(f.source))).map((f) => f.file)).toEqual([]);
    const reader = all.find((f) => f.file === LEGACY_READER)!;
    expect(code(reader.source).match(/captureMode|capture_mode/g)!.length).toBeGreaterThan(0);
    expect(reader.source).toMatch(/function upgradeLegacyRecording/);
    expect(all.filter((f) => /export type \w*Mode\s*=\s*\(?typeof\s+\w*MODES/.test(f.source)).map((f) => f.file)).toEqual(["motion/trackingMode.ts"]);
  });

  it("the app creates exactly ONE TrackingModeStore and hands that same instance to every consumer", () => {
    const app = all.find((f) => f.file === "components/MotionCaptureApp.tsx")!;
    expect(app.source.match(/new TrackingModeStore\(/g)).toHaveLength(1);
    expect(app.source).toMatch(/new BodyActionRuntime\([^)]*trackingMode\)/);
    expect(app.source).toMatch(/trackingMode=\{runtime\.trackingMode\}/);
    // Components read it through the store, never keep a React copy.
    const components = inDir("components/").filter((f) => /trackingMode/i.test(f.source));
    expect(components.filter((f) => /useState<TrackingMode>|useState\(\s*["'](fullBody|upperBody|handsOnly)/.test(f.source)).map((f) => f.file)).toEqual([]);
  });

  it("the Body diagnostic recorder only observes: it never drives the runtime", () => {
    const recorder = ["BodyDiagnosticRecorder.ts", "recording.ts"].flatMap((f) => inDir(`perception/bodyActions/diagnostics/${f}`));
    expect(recorder).toHaveLength(2);
    expect(recorder.filter((f) => /runtime\.(push|tick|configure|resetInput|initialize|dispose)\(/.test(code(f.source))).map((f) => f.file)).toEqual([]);
  });

  it("actions and hand gestures never feed the puppet or tracking pipeline", () => {
    expect(violations([...inDir("puppet/"), ...inDir("motion/"), ...inDir("tracking/")], /bodyActions|ActionRecognition|handGestures|HandGesture/)).toEqual([]);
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
    const hand = [...inDir("perception/handGestures/"), ...inDir("components/diagnostics/HandModelTab")];
    expect(hand.filter((f) => /\.normalization\b|\bmean\s*\[|\bstd\s*\[|invStd|inv_std|standardi[sz]e\(/i.test(code(f.source))).map((f) => f.file)).toEqual([]);
    expect(violations(hand, /motion\/|smoothing|puppet|MotionFrame|MotionObservation|handNormalization$|runtimeHandAdapter$|adapters\/hagrid/)).toEqual([]);
  });

  // --- Product / research boundary ----------------------------------------------------
  it("product code never imports historical training / dataset tooling (research/)", () => {
    expect(research.length).toBeGreaterThan(20);
    expect(violations(all, /(^|\/)research\/|adapters\/ntu|adapters\/hagrid|\/ntu\//)).toEqual([]);
  });

  // --- NTU source adapter (research/body-actions/ntu) ----------------------------------
  const NTU_ADAPTER = () => inResearch("research/body-actions/ntu/").filter((f) => /\/(ntu[A-Z]\w*|index)\.ts$/.test(f.file) && !/\.test\.ts$|ntuBuilders/.test(f.file));
  it("only the NTU adapter itself knows NTU: canonical, temporal and preprocessing never mention it", () => {
    // (canonicalBodySpec.ts carries a pre-existing, documentation-only NTU source table; it imports nothing NTU)
    const neutral = ["perception/temporal/", "perception/preprocessing/", "perception/adapters/CanonicalObservationBuffer.ts"].flatMap(inDir);
    expect(neutral.filter((f) => /\bntu|kinect/i.test(code(f.source))).map((f) => f.file)).toEqual([]);
  });

  it("the NTU adapter is pure and runtime-independent: no Node APIs, no motion/tracking runtime domain", () => {
    const ntu = NTU_ADAPTER();
    expect(ntu.length).toBe(7);
    expect(violations(ntu, /^node:|^fs$|^path$|^@\/(?!math\/types$|perception\/canonical\/canonicalBodySpec$|perception\/canonical\/types$)|motion\/|tracking\/|runtimeBodyAdapter|runtimeHandAdapter/)).toEqual([]);
  });

  it("the NTU parser knows only the file format (no selection, canonical mapping or dataset policy)", () => {
    const parser = inResearch("research/body-actions/ntu/ntuParser.ts");
    expect(parser).toHaveLength(1);
    expect(violations(parser, /^(?!\.\/ntuJoints$|\.\/ntuTypes$).*/)).toEqual([]);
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
      "perception/canonical/canonicalHand2DTransforms.ts",
      "perception/handGestures/model/hand2DFeatures.ts",
      "perception/handGestures/model/hand2DNormalization.ts",
    ]);
    expect(violations(files, /^@\/(?!math\/types$)|adapters\/|\/handNormalization$|runtimeHandAdapter|canonical\/types$|motion|tracking|^node:/)).toEqual([]);
    expect(files.filter((f) => /mediapipe|hagrid|RawTrackingFrame|MotionObservation|\bworld\b/i.test(code(f.source))).map((f) => f.file)).toEqual([]);
  });

  it("the HaGRID adapter (research/hand-gestures/hagrid) is pure: it reads only the CanonicalHand2D contract", () => {
    const hagrid = inResearch("research/hand-gestures/hagrid/").filter((f) => !/\.test\.ts$/.test(f.file));
    expect(hagrid.length).toBe(5);
    expect(violations(hagrid, /^node:|^fs$|^path$|^@\/(?!math\/types$|perception\/canonical\/canonicalHand2D$|perception\/canonical\/canonicalHandSpec$)|motion\/|tracking\/|runtimeHand|\/handNormalization$|preprocessing\//)).toEqual([]);
  });

  it("the Hand2D debug view (research/hand-gestures/inspect) reads only the Hand2D contract and R1", () => {
    const debug = inResearch("research/hand-gestures/inspect/hand2DDebug.ts");
    expect(debug).toHaveLength(1);
    expect(violations(debug, /^(?!@\/math\/types$|@\/perception\/canonical\/canonicalHand2D$|@\/perception\/canonical\/canonicalHandSpec$|@\/perception\/handGestures\/model\/hand2DFeatures$).*/)).toEqual([]);
    expect(debug.filter((f) => /mediapipe|hagrid|RawTrackingFrame|MotionObservation|\bworld\b/i.test(code(f.source)))).toEqual([]);
  });

  it("the runtime 2D adapter reads only RawTrackingFrame image keypoints (no side, world, quality, mirror or 3D path)", () => {
    const adapter = inDir("perception/adapters/runtimeHand2DAdapter.ts");
    expect(adapter).toHaveLength(1);
    expect(violations(adapter, /^(?!@\/tracking\/types\/RawTrackingFrame$|\.\.\/canonical\/canonicalHand2D$|\.\.\/canonical\/canonicalHandSpec$).*/)).toEqual([]);
    expect(code(adapter[0].source)).not.toMatch(/\.world\b|\.side\b|classifierSide|\.confidence\b|\.quality\b|\.track\b|\.detection\b|MotionObservation|MotionFrame|mirror|\bz\b/i);
    expect(code(adapter[0].source)).toMatch(/\.image\b/);
  });

  it("body actions and hand gestures are independent perception systems (only read-only UI sees both)", () => {
    expect(violations(inDir("perception/bodyActions/"), /handGestures|HandGesture/)).toEqual([]);
    expect(violations(inDir("perception/handGestures/"), /bodyActions|BodyAction/)).toEqual([]);
    // View-models, the console logger and the live / console UI only READ snapshots / listen to events.
    const readers = [...inDir("ui/"), ...inDir("components/live/"), ...inDir("components/console/")];
    expect(readers.length).toBeGreaterThan(8);
    const DRIVES = /\.(configure|initialize|tick|dispose|resetInput|setPredictionHistoryPaused)\(|\b(body|hands|runtime|actions|handGestures)\.push\(|trackingMode\.set\(/;
    expect(readers.filter((f) => DRIVES.test(code(f.source))).map((f) => f.file)).toEqual([]);
    // Diagnostics may only (re)load a model; never configure, feed or tick a runtime.
    expect(inDir("components/diagnostics/").filter((f) => /\.(configure|tick|dispose|resetInput)\(|\b(body|hands|runtime)\.push\(|trackingMode\.set\(/.test(code(f.source))).map((f) => f.file)).toEqual([]);
  });

  it("one control → one location: every tunable control and the Tracking Mode selector live only in the Settings sheet", () => {
    const CONTROLS = ['label="Tracking Mode"', '"Enter confidence"', '"Retain confidence"', '"Consecutive predictions"', '"Release delay"', 'label="Cooldown"',
      '"Body inference cadence"', '"Hand inference cadence"', 'label="Smoothing"', 'label="Responsiveness"', 'label="Character"', '"Mirror preview"', '"Body skeleton"',
      '"Hand landmarks"', '"3D grid"', '"Root motion"', '"Hand IK (contact)"', ">Reset mannequin<"];
    for (const c of CONTROLS) {
      const owners = inDir("components/").filter((f) => code(f.source).includes(c)).map((f) => f.file);
      expect(owners, c).toEqual(["components/settings/SettingsSheet.tsx"]);
    }
    expect(all.filter((f) => /trackingMode\.set\(/.test(code(f.source))).map((f) => f.file)).toEqual(["components/settings/SettingsSheet.tsx"]);
    expect(all.filter((f) => /\.configure\(/.test(code(f.source)) && f.file.startsWith("components/")).map((f) => f.file)).toEqual(["components/settings/SettingsSheet.tsx"]);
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
    const handLoader = all.find(f => f.file === "perception/handGestures/runtime/OnnxHandGestureBackend.ts")!.source;
    expect(handLoader.match(/\bfetch\(/g)).toHaveLength(1);
    expect(handLoader).toContain("fetch(HAND_GESTURE_METADATA_URL");
    expect(handLoader).toContain('HAND_GESTURE_METADATA_URL = "/models/hand-gestures/hand_gesture_mlp_v1.metadata.json"');
    expect(handLoader).not.toMatch(/XMLHttpRequest|sendBeacon|WebSocket\(/);
    const loader = all.find(f => f.file === "perception/bodyActions/runtime/OnnxBodyActionBackend.ts")!.source;
    expect(loader.match(/\bfetch\(/g)).toHaveLength(1);
    expect(loader).toContain('fetch("/models/body-actions-v1/body_action_lstm_v1.metadata.json"');
    expect(loader).not.toMatch(/XMLHttpRequest|sendBeacon|WebSocket\(/);
  });
});
