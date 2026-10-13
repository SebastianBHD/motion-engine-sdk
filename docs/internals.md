# Internals (maintainers)

How the engine is built, which parts are frozen, and which test protects what. Consumers only need the README.

## Pipeline

```
<video> (webcam via CameraManager, or the app's element)
  └─ TrackingRuntime ── one step per NEW video frame (requestVideoFrameCallback, rAF fallback), skipped while busy
       └─ MediaPipeMotionTracker (src/tracking/mediapipe — the ONLY MediaPipe code; main thread, synchronous)
            pose + hands on one pinned VideoFrame → RawTrackingFrame (provider-neutral; image + world keypoints,
            anatomical hand sides from HandSideTracker, hand quality, de-duplication)
       └─ MotionPipeline → MotionNormalizer → MotionObservation (unsmoothed; pelvis-relative canonical meters)
       └─ MotionStore.publish(raw, observation)
            ├─ TrackingFrameBuilder (src/output) → public TrackingFrame       [consumer-facing; never a model input]
            ├─ BodyActionRuntime.push(observation)  ── tick() every 33 ms ──→ ONNX worker (Body Actions V1)
            └─ HandGestureRuntime.push(raw)         ── tick() every 33 ms ──→ ONNX worker (Hand Gestures V2)
MotionEngine (src/engine) owns lifecycle, sources, TrackingModeStore, modules, events, errors.
```

## Frozen contracts (do not change without a new model version)

| Contract | Where | Protected by |
|---|---|---|
| Production models + metadata (byte-identical) | `assets/models/**`, SHA-256 pinned in `scripts/stage-assets.mjs` | `tests/*/…OnnxGolden.test.ts`, `tests/engine/assets.test.ts`, staging refuses other bytes |
| CanonicalBody V1 (15 joints, order), CanonicalHand, CanonicalHand2D | `src/perception/canonical/` | `tests/perception/canonicalAdapters.test.ts`, `preprocessingParity.test.ts` |
| 30 Hz grid, resampling (max gap 150 ms), windows | `src/perception/temporal/`, `windows.ts`, `constants.ts` | `tests/perception/temporal.test.ts`, golden `tests/fixtures/preprocessing-v1/` |
| Preprocessing V1 (body + 3D hand) | `src/perception/preprocessing/` | golden fixtures (bit-exact), `bodyNormalization.test.ts` |
| Body Actions V1: T = 30, stride 2 (15 Hz), 64 features, 17 classes | `src/perception/bodyActions/model/` | `bodyActionInput.test.ts`, `bodyActionOnnxGolden.test.ts`, browser worker parity |
| Body readiness (all 15 joints + root, enter 400 ms, exit 300 ms) | `src/perception/bodyActions/runtime/bodyReadiness.ts` | `bodyReadiness.test.ts` |
| Body decision presets (responsive = enter 0.6 / retain 0.5 / 1 confirmation / release 200 ms / cooldown 100 ms; conservative = 0.85 / 0.65 / 3 / 600 / 500) | `src/perception/bodyActions/model/decision.ts` | `bodyActionDecision.test.ts`, `bodyRuntimeRegression.test.ts` |
| Hand Gestures V2 model: same R1 / F = 92 input, 17-class contract (classesVersion 1) and embedded normalization as V1; provenance (PALM cycle A2-FINAL, model 2.1.0; previous: Stage 1 A1-FINAL 2.0.0) in its sidecar `provenance` | `assets/models/hand-gestures/hand_gesture_mlp_v2.1.*` | `handGestureOnnxGolden.test.ts`, `handGestureRuntime.test.ts` |
| Hand R1 static features, F = 92 (2 × 43 slot + 6 pair) | `src/perception/handGestures/model/` | golden `tests/fixtures/hand-r1-features-v1/`, `hand2DFoundation.test.ts` |
| Hand A / B / Pair batching (slot A = smaller wrist image x), 12 Hz cadence | `src/perception/handGestures/runtime/HandGestureRuntime.ts` | `handGestureRuntime.test.ts`, `handGestureOnnxGolden.test.ts` |

`tests/architecture.test.ts` enforces the layering: MediaPipe only in `tracking/mediapipe`; the perception contract is
deterministic and never imports the engine, the output stage, UI or app code; public modules expose only SDK-owned
types.

## Above the frozen models (V1 SDK behavior)

- **Body lifecycle** (`src/engine/bodyActionEvents.ts`): start/end are transitions of the runtime's own accepted action
  (`decision.detected`); no new policy.
- **Hand acceptance** (`src/engine/handGestureAcceptance.ts`): per anatomical hand, the same pure `decide()` state
  machine with internal presets (responsive: enter 0.7 / retain 0.5 / 2 confirmations / release 150 ms / no cooldown;
  conservative: 0.85 / 0.6 / 4 / 300 ms / 250 ms). `no_gesture` and two-hand classes are never accepted; the pair
  hypothesis is advanced/raw only. Each Hand cycle records its source hand (side, trackId) at submission.
- **Output stage** (`src/output/`): public joints, orientation (palm frame, image direction, body facing) and velocity
  (One Euro position filter → finite difference on frame timestamps → 4 Hz low-pass; reset on session / track change,
  invisibility, gaps > 250 ms).

## Assets

`npm run build:assets` stages `dist/assets/` (MediaPipe WASM from the pinned `@mediapipe/tasks-vision`, the three
landmarker models downloaded once into `.cache/` and verified by SHA-256, ONNX Runtime Web WASM, both production models,
both workers, `manifest.json`). The workers import ONNX Runtime relative to their own URL, so the whole directory works
under any base URL. `bin/motion-engine-sdk.mjs copy-assets` installs it in a consumer app.

`@mediapipe/tasks-vision` is an exact-version dependency: its JavaScript must match the packaged WASM.

## Known open issues

- **Hand viewpoint ambiguity (2D input):** with R1 / F = 92, a fist with the knuckles toward the camera or upward and a
  point aimed at the camera can map to nearly the same features; Hand Gestures V2 occasionally reads such a fist as point.
- **Palm boundary (V2.1):** palm now covers naturally relaxed and partially flexed open hands, which is what makes it a
  stable scroll gesture. A loosely half-closed relaxed hand can also be read as palm (V2.0 read it as grip); a real
  grip (claw) and a fist are not.
- **Two-hand routing:** the pair hypothesis is closed-set; arbitrary two-hand poses tend to become a two-hand class
  (no "two hands, no gesture" class exists). Hence raw/experimental only.
- **pose_landmarker_full.task** is only available from MediaPipe's `latest` URL; staging fails loudly if those bytes ever
  change. Decide before publishing whether to vendor the file.
- MediaPipe runs on the main thread (≈ 25–40 ms per frame on typical laptops).
