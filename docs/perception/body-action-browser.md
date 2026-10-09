# Body Actions V1 browser observer and inspector

The body model is a parallel observer of **unsmoothed `MotionObservation`**. It never supplies a pose, animation,
reaction or dialogue to the puppet. The existing pipeline remains MediaPipe → RawTrackingFrame → MotionNormalizer
→ MotionObservation → MotionSmoother → MotionFrame → Retargeter → rig → React Three Fiber.

## Integration and ownership

`MotionCaptureApp` creates one `BodyActionRuntime`, subscribes it to `MotionStore` observations in an effect,
and tears it down on unmount. Start/stop/camera changes reset input history. The model initializes independently
of camera initialization; camera startup never awaits classification. A 33 ms poll schedules observer work,
**not temporal sampling** (polling never changes window content — see below and `body-diagnostics.md`). React uses `useSyncExternalStore`; camera-frequency observations do not cause UI renders.

```
MotionStore observation (not smoothed MotionFrame)
 → CanonicalObservationBuffer.push
 → existing runtimeBodyAdapter → CanonicalBody V1
 → existing session-anchored 30 Hz grid, stride 2
 → existing buildBodyWindow / Preprocessing V1
 → positions [30,15,3], mask [30,15], root [30,3], rootMask [30]
 → encodeBodyActionInput + persisted training statistics
 → Float32Array(1920), shape [1,30,64]
 → dedicated worker, ONNX Runtime Web WASM
 → float32 logits [1,17]
 → stable softmax, complete RawPrediction
 → configurable decision state → DetectedAction | null + bounded transition history
```

Pure contracts, features, probabilities and decisions live in `src/perception/bodyActions/model/`. Browser lifecycle, clocks,
worker transport and scheduling live in `src/perception/bodyActions/runtime/`. The React inspector only subscribes and
changes settings. Existing canonical/preprocessing/temporal APIs are reused. No frozen contract, manifest,
class map, split, ONNX graph, checkpoint or training statistic was changed.

## Exact input encoding and compatibility

The supplied sidecar is the source of class labels and statistics. `inputEncoding.name = bodyActionsFrameFeaturesV1`
is an explicit discriminator: it selects a validated encoded input, rather than inferring an encoder from tensor
shape. An absent discriminator still selects the original four body tensors (or original hand layouts).
Unknown encodings fail. Both paths retain schema/preprocessing versions, canonical rate, joint order, stride,
length, names, shapes and float32 checks. Batch must be dynamic `B` or 1 for this batch-1 browser consumer.
The encoded path additionally validates T=30, stride=2, 64 features, root inclusion, 17 unique labels and matching
contiguous classes, validity columns, positive finite standard deviations, and float32 `[B,17]` output.
The loader also requires model identity and SHA-256; the worker verifies the downloaded graph hash.

Features are row-major, oldest timestep first. For each CanonicalBody joint j=0…14, columns 4j…4j+3 are
`[standardized x × valid, standardized y × valid, standardized z × valid, raw valid]`.
Root occupies columns 60…63 in the same order. CanonicalBody's existing joint order is authoritative.
Validity columns 3,7,…,59,63 remain exactly 0/1; graph frame validity uses only 3,7,…,59.

For each coordinate, the implementation uses:

```
f32(f32(f32(x - f32(mean)) / f32(std)) * valid)
```

`x` is already a Preprocessing V1 float32 value. This reproduces NumPy/PyTorch's float32 subtraction, division,
and multiplication, including signed zero in masked coordinates. **Do not shortcut missing values to +0 before
standardization**, standardize validity flags, recompute statistics, or normalize webcam distributions.
Non-binary masks, wrong lengths, non-finite coordinates (even masked ones), and non-finite encoded values fail.
Statistics come only from `metadata.inputEncoding.standardization`; no fitting occurs in the browser.

## Lifecycle, scheduling and performance

ONNX Runtime Web **1.30.0**, `executionProviders: ["wasm"]`, `numThreads=1`, graph optimization `all`.
`public/body-action.worker.mjs` is a dedicated ES-module worker. ORT proxy is disabled because execution already
runs off the UI thread. No SharedArrayBuffer, COOP/COEP, WebGPU, or CDN is needed. `scripts/setup-onnx.mjs`
copies the installed package's WASM bundle/glue/binary to `/onnxruntime/` on postinstall and `setup:assets`.
The worker imports that static ES module, avoiding bundler-specific WASM/proxy path rewriting.
See [ORT deployment](https://onnxruntime.ai/docs/tutorials/web/deploy.html) and
[WASM environment flags](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html).

Lifecycle: idle → loading metadata → validation → worker creation → fetch/hash-check ONNX → session creation →
probe actual `[1,30,64]` → finite `[1,17]` → ready. The zero-input probe validates I/O and is **never** published
as a prediction. Failures enter error with a visible Load / retry control. Loading has a 30 s timeout; inference
has a 10 s worker timeout. Disposal terminates the worker and rejects pending transport requests. Effect cleanup,
late initialization, camera restarts, and old inference completions are protected by lifecycle/input generations.

The canonical grid is anchored to the first observation of each session. Endpoints use even grid indices,
so windows have a fixed 15 Hz phase. Thirty timesteps have **2.0 s nominal duration and 1.933… s first-to-last span**.
No poses are duplicated to fill startup history. Fill count counts elapsed model-grid slots, not valid body frames.
A full window may contain masked missing timesteps; existing normalization requires sufficient shoulder-width
samples. The runtime additionally withholds predictions when the current body or latest model timestep is missing.

**Tracking Mode and readiness gate.** Body Actions V1 runs only in the Full Body tracking mode, and only on windows the Body
Readiness Gate allows (complete canonical body + root, hysteresis, clean 30-step window). See `body-diagnostics.md` §6.

**Window identity and cadence.** A window is identified by `(sessionId, endGridIndex)`; ends are even grid indices,
so a new unique window exists every 66.7 ms (≤ 15 unique windows/s). The window ending at `e` is built
**causally and deterministically**: from the session's frames with timestamp ≤ the first observation at or after grid
time `e` (`CanonicalObservationBuffer.causalBodyWindow`). Its tensor therefore depends only on the observation stream,
never on when the poll runs. Cadence = every k-th unique window (`{e : (e/2) mod k = 0}`, 15/k Hz; default k = 1,
every window); the slider picks k. Each poll submits at most the newest due cadence window; a window is never
submitted twice. A busy flag permits one inference only, without a queue; a due window waits for the worker and newer
targets supersede older ones. Tracking frequency, 30 Hz canonical grid, 15 Hz model rate, inference cadence and render
frequency are distinct. The input's ArrayBuffer is transferred to the worker after its FNV-1a fingerprint is taken.
Counters (ticks, unique windows, duplicates, cadence skips, superseded, busy, rejections, successes, raw updates,
raw clears by reason) are exposed in the inspector. History is 20 events; canonical retention is the existing 4 s.
Latency measures `session.run` inside the worker (excludes transfer/preprocessing), with latest and lifetime mean.

**RAW persistence.** The last successful raw prediction stays visible until a newer success replaces it or one of
these explicit, counted reasons clears it: `session_reset`, `camera_stopped`, `tracking_stale` (no observation for 1 s),
`body_unavailable` (no observation with a valid body joint for 500 ms), `raw_expired` (no newer successful inference
for max(1 s, 2.5 cadence periods)), `inference_failed`, `observation_rejected`. A clear also resets acceptance evidence.
Polls without a new window, duplicate windows, cadence skips, a busy worker, rejected windows (preprocessing / newest
timestep missing) and late results (> 1 s, discarded) change only the INPUT / INFERENCE status, never RAW. A single
missing-body frame therefore no longer clears RAW or acceptance (it previously did, on every 33 ms poll that saw it).
Recovery in the same tracking session preserves the original grid anchor and the existing missing-gap/window policy. Initialization/inference errors are isolated from the
puppet. An error does not alter tracking or retargeting settings.

## Raw predictions and decisions

This is a **17-way closed-set classifier**. There is no trained idle, background, unknown or no-action class.
Argmax always has a label, including when standing still. `RawPrediction` retains raw logits, the complete
softmax distribution and ranked results. Stable softmax subtracts the maximum logit before exponentiation.
`DetectedAction` is nullable runtime postprocessing. Low confidence never discards the raw distribution.

Initial, uncalibrated defaults (chosen for conservative live evaluation, not optimized against the held-out test):

| Setting | Initial value | Behavior |
|---|---:|---|
| Enter confidence | 0.85 | top class must reach this to start confirmation |
| Confirmation | 3 consecutive completed predictions | class changes/low confidence reset the candidate |
| Retain confidence | 0.65 | current accepted class can remain below enter threshold |
| Release delay | 600 ms | below retention for this long releases on the next prediction |
| Cooldown | 500 ms | only the released class is temporarily blocked from re-entry |

Retention uses the accepted class's current probability, not just raw argmax. While that probability is at or
above 0.65, the action remains accepted; recovery cancels release and clears a pending challenger. When it falls
below retention, the release timer begins **and** a different raw Top-1 at/above enter starts accumulating consecutive
confirmations. Class changes restart at one, low confidence resets to zero. Evidence is preserved across release;
acceptance requires both release completion and N confirmations. If both become true on one evaluation, the runtime
transitions directly to the new action without a forced No Action frame. Confirmed candidates waiting on release
remain capped at N and must keep qualifying on each evaluation.

Cooldowns are **per released class**, starting once when that class is actually released. They block re-entry, not
candidate accumulation. Other classes can enter immediately once their own release/confirmation requirements are
satisfied. A cooled-down candidate can accumulate N confirmations, but must supply a fresh qualifying evaluation
at/after its deadline to enter; expiration alone never fires an action. If several cooldowns overlap, each retains
its own deadline (bounded by the 17 classes). Missing/stale input releases immediately and clears evidence. It starts
a cooldown only if an action was actually active; repeated invalid observations do not extend that deadline or
create a global cooldown when no action exists.

Timers still use the runtime's **monotonic inference-completion clock** (`now`), not session-relative input-window
timestamps displayed in Prediction History. Overlapping 2-second windows count as individual completed evaluations;
the decision layer does not impose an extra non-overlap requirement or deduplicate their evidence. Existing runtime
stale/session-output guards are unchanged. Missing/preprocessing-rejected observations can reset confirmation between
two recorded inference rows, so adjacent history rows need not mean uninterrupted decision evidence.

Changing tuning settings clears acceptance/confirmation and cooldowns, as before. Session/camera resets do likewise.
Those resets and invalid-input reasons are now recorded for diagnostics. Accepted-transition history remains bounded
to 20 entries, clearing on session/camera resets. These heuristics cannot reliably detect unknown activities: even a
confident stable prediction may be wrong. Thresholds remain uncalibrated and unchanged; model/domain false positives
are outside this change.

### Decision diagnostics

Each successful inference captures an immutable `DecisionDiagnostics` snapshot in Prediction History: raw Top-1 and
confidence, final detected action, previously detected action with its current probability, previous/current candidate,
candidate count/required count, enter/retain thresholds and pass results, release activity/remaining milliseconds,
raw-class cooldown activity/remaining time/action, all active per-class cooldowns, primary `decisionReason`, separate
`candidateReason`, evaluation clock, and the most recent evidence reset's reason/time. Confirming frames keep their
terminal N/N progress in diagnostics even though pending candidate state is cleared after acceptance. Later tuning,
resets, predictions, or history pauses do not rewrite earlier entries. Live diagnostics and the main detected action
come from the same published decision state; there is no independent UI acceptance rule.

Primary reasons include `candidate_started`, `candidate_progress`, `candidate_reset_class_changed`,
`candidate_reset_below_threshold`, `below_enter_threshold`, `candidate_confirmed`, `retaining_current_action`,
`current_action_releasing`, `released_current_action`, `transitioned_to_new_action`, `blocked_by_cooldown`, and
`input_invalidated`. `candidateReason` explains evidence changes even when release/cooldown is the primary blocker.
The UI renders counts separately rather than embedding them in a dynamically named reason string. “Last evidence
reset” reports how long before that evaluation it occurred, so a missing-body tick invisible in raw history can be
identified. Detailed reproduction and regression cases: [decision-layer investigation](body-action-decision-investigation.md).

## Inspector

Below the recognizable webcam/puppet pair: accepted action or NO ACTION DETECTED, confidence meter, collection
status/count, model state, raw top five and latency. Expand “Action recognition diagnostics & tuning” for:
all 17 probabilities (raw top outlined, accepted green, both also text-labelled), oldest→newest mask strip,
valid/missing body and root timesteps, latest observation status, model/version/input dimensions, cadence,
latency mean, completed/busy counts, candidate/confirmation, release state, tuning sliders and transition history.
The existing ML foundation inspector remains available for scale/yaw and detailed canonical diagnostics.

### Prediction History for live experiments

The separate **Prediction History** section records every successfully published inference, including raw results
whose detected action is null. It lives in `BodyActionRuntime`'s in-memory snapshot, capped at **120 entries**
(8 s at the default 15 Hz cadence; longer at lower cadences), newest first. It does not recompute
predictions. Each entry copies the raw Top-5 labels/indices/probabilities (Top-1 is the first item), detected action
and its probability or null, camera session ID, session-relative input-window timestamp, window fill count, body
validity mask, root-valid timestep count, input observation status, and inference latency. Input diagnostics belong
to that inference's window, even if tracking advances while ONNX runs. Existing stale/invalid-output rejection
continues unchanged; discarded results are not published predictions.

Compact rows expose time, raw Top-1 and detected/no-action; expand several rows together to compare their Top-5
distributions and Body/Root validity. **Pause History** freezes additions at inference completion; tracking, temporal
sampling, inference and decisions continue. **Resume History** records new completions without backfilling the pause.
**Clear History** clears only this raw prediction list, preserving pause state, accepted-action history, model,
temporal buffer and tracking. Existing entries survive camera stops, session changes and missing-body states so
an experiment remains inspectable; session IDs disambiguate relative times after restart. Reloading/unmounting the
application discards this in-memory runtime. The memoized history view updates only when its entries or pause state
change, not on tracking ticks.

### Exact tracking / model-input snapshots

Each expanded prediction now includes **Tracking / Model Input**, captured from the same `BodyWindow` used
by `encodeBodyActionInput`, before submitting the asynchronous inference. It stores the window's session-relative
start/end times, timestep count, shoulder-width scale, and three scalar diagnostics for each of the 15 canonical
joints and the separate root channel: valid timestep count, adjacent-valid-pair count, and accumulated movement.
Later observations, inference completion, or opening an older row cannot replace those values. No tensors, images,
complete observations, or camera frames are retained by these diagnostics; the existing 120-entry limit applies.

**Valid** means exactly `window.tensors.mask[t * 15 + joint] === 1`, or `rootMask[t] === 1` for root.
These are the binary masks passed unchanged into the model's feature encoding. They are not image visibility counts.
The existing runtime adapter requires finite measured coordinates and confidence at least 0.5, after existing body
plausibility checks. Derived pelvis, shoulder center and head require both contributing hips, shoulders or ears.
The canonical resampler may interpolate eligible valid neighbors up to 150 ms apart. Preprocessing additionally
requires a usable window scale and valid shoulder center at that timestep. Root uses its own valid translation,
origin and minimum-sample rules. Consequently a valid timestep can be interpolated rather than directly measured.
No gate, interpolation rule, mask, threshold or input value changes in this diagnostic extension.

**Motion (SW)** is `sum(||p[t] - p[t-1]||₂)` over adjacent model timesteps where that channel's mask is 1 at
both endpoints. Coordinates are the existing preprocessed float32 positions, **before training standardization**:
shoulder-center-relative, rotated by the window yaw and divided by the window's median shoulder width. Units are
shoulder widths; the corresponding scale in meters is shown. Root uses the existing separately centered, scaled
and rotated root tensor. Joint motion excludes shared translation; root shows translation separately. Pairs reports
how many of the 29 possible displacements contributed. Missing samples are never bridged. With no valid pair,
movement is null (`—`); zero means usable pairs with no displacement. This is accumulated distance, not velocity
or a jitter classifier. Compare pair coverage alongside totals; fewer valid pairs can reduce measured movement.

The UI groups core (pelvis, shoulder center, head), left/right arms (shoulder, elbow, wrist), left/right legs
(hip, knee, ankle), and root. Complete / partial / missing indicators mean exactly T / between 0 and T / 0 valid
timesteps. Always-present **Clapping-related body joints** repeats both arms; **Staggering-related body joints**
repeats pelvis, both hips, knees and ankles. These are display-only groupings, independent of the prediction.
The body model does not consume hand/finger landmarks.

**Latest source image positions at inference submission** is a separate single-frame snapshot, not a window
statistic. `MotionCaptureApp` supplies the already available project-owned `RawTrackingFrame` beside its matching
unsmoothed observation. For both wrists, knees and ankles, runtime copies a bounds flag and source confidence;
finite unmirrored normalized image x/y inside the inclusive `[0,1]` interval mean Inside. Outside means a finite
coordinate is out of bounds; absent/nonfinite coordinates mean Unavailable. Confidence does not control this flag.
Source session and timestamp must match the observation; otherwise the optional snapshot is unavailable.
The source timestamp is stored relative to the session anchor, so its timing remains explicit even when the latest
source frame is newer than the last model-grid sample. These estimated image positions are not proof of actual
visibility or absence of occlusion. No MediaPipe indices, second tracker, or rendered-puppet pose are consulted.

The reduction runs only for an evaluated cadence window (≤ 15 Hz). The six source checks copy compact values when
an observation arrives and do not publish camera-frequency React updates. Model encoding, scheduling, decision
semantics, smoothing and tracking remain unchanged.

Focused coverage: `tests/bodyActions/bodyActionWindowDiagnostics.test.ts` checks masks, all groups, full/partial/missing
ankles, deterministic movement, gaps, root, immutable reductions and source bounds. Runtime tests hold inference
pending while newer observations arrive and verify the saved window/source remain unchanged. Browser tests compare
old partial-ankle rows with recovered full-validity rows and verify existing decision, Top-5, Pause/Resume/Clear behavior.

Files for this extension:

```
src/perception/bodyActions/model/windowDiagnostics.ts                 (new)
src/perception/bodyActions/runtime/sourceDiagnostics.ts            (new)
src/components/diagnostics/ModelInputDiagnostics.tsx           (new)
tests/bodyActions/bodyActionWindowDiagnostics.test.ts             (new)
src/perception/bodyActions/runtime/BodyActionRuntime.ts
src/components/MotionCaptureApp.tsx
src/components/diagnostics/BodyModelTab.tsx (+ live/LivePredictions.tsx, console/; see docs/ui/developer-ui.md)
src/app/globals.css
tests/bodyActions/bodyActionRuntime.test.ts
tests/browser/bodyActions.spec.ts
docs/perception/body-action-browser.md
```

## Discrepancies and limits found during discovery

1. **Compatibility:** original four preprocessing inputs versus one encoded input; resolved through the explicit
   versioned encoding discriminator and strict encoder-specific checks. Raw preprocessing tensor contracts remain intact.
2. **Temporal rate:** metadata says canonicalRateHz=30 and modelRateHz=15. These agree through modelStride=2;
   the browser does not replace the canonical grid with a separate 15 Hz sampler.
3. **Missing-frame policy:** frozen Body Actions V1 dataset sampling directly selects on-grid frames and preserves
   explicitly missing NTU frames. The live canonical resampler can bridge valid neighbors up to 150 ms apart.
   Existing documentation measured a difference in 10/44,937 complete evaluation windows. This is a known
   dataset/live policy distinction, not an encoder discrepancy; both existing policies are preserved, and masks
   are exposed. Encoder parity covers missing timesteps; it does not claim the two sampling policies are identical.
4. **Sensor semantics:** NTU uses Kinect camera-space translation and Head; the live adapter uses approximate
   monocular root translation and the ear midpoint. Depth noise, visibility/plausibility gating, framing, occlusion,
   and missing lower limbs may change model behavior. No undocumented compensation was added.
5. **Export documentation:** its historical checkpoint example was `20260930-024201-baseline`; the actual installed
   sidecar identifies `20260930-033203-baseline`, bestEpoch 35. Runtime trusts the installed sidecar and verifies its
   ONNX hash, not a documentation example. Existing export parity is 69 inputs, max logit difference 2.86e-6.
6. **Calibration:** no live accuracy claim is established. NTU validation/test metrics do not measure webcam accuracy.
   Waving/pointing/salute, clapping/palms, and kicking/staggering deserve attention. No held-out test tuning was done.

## Deterministic verification

`tests/fixtures/body-actions/browser-input.json` pins the production metadata SHA-256 and contains the expected
float32 bytes from **the actual** `onnx_export.standardized_frame_features`, for all 29 existing real NTU parity
windows plus all-missing, mixed-mask/nonzero-masked-coordinate, and missing-root cases. TypeScript asserts all
1,920 float32 bit patterns equal Python, with no tolerance (including negative zero). Existing upstream parity
covers TypeScript/Python Preprocessing V1. New Python tests regenerate the fixture and compare it bit-for-bit
against the notebook's real `build_frame_features` with production statistics. Thus the chain covers shared
preprocessing → exported stats → feature encoding → notebook training input.

`tests/fixtures/body-actions/browser-logits.json` provides Python ONNX Runtime CPU outputs for four of those cases. Playwright
runs the real production graph through the browser worker and compares logits within 1e-4, as well as exercising
inspector replay, acceptance/history, missing bodies, camera startup after either asset fetch fails, and retry.
Browser tests use synthetic camera/replayed observations: they do not establish real-person recognition quality.

```
npm test
python3 -m unittest discover -s research/body-actions/training
npm run typecheck
npm run lint
npm run build
npm run test:browser
```

`PLAYWRIGHT_BASE_URL` can select another local URL/port. Browser tests use installed Google Chrome (`channel: chrome`) and reuse a local dev server on port 3000, or start one when absent. For a
machine without Chrome, install Chrome or switch Playwright's channel to its installed Chromium. To reproduce
golden files deliberately: `python3 research/body-actions/training/browser_input_fixture.py` (requires NumPy, PyTorch and
ONNX Runtime). No golden file is automatically rewritten by TypeScript tests. Test fixtures never use the held-out
test split for tuning. Existing Python export tests export temporary synthetic models only; the supplied production
ONNX file is never rewritten.

## Webcam evaluation steps

1. Run `npm install`, then `npm run dev`, and open http://localhost:3000 in Chrome. Postinstall copies local runtime
   assets. If asset setup was skipped, run `npm run setup:assets`. The supplied `.onnx` and `.metadata.json` must
   remain in `public/models/body-actions-v1/` (existing project policy excludes model assets from version control).
2. Wait for “Model ready”, click **Start camera**, and grant camera permission. Frame the whole body, including feet,
   shoulders and head. Keep the app tab visible. Puppet movement continues independently of action recognition.
3. Open **Action recognition diagnostics & tuning**. Wait until 30/30; inspect valid body/root timesteps. Startup
   history must be collected anew after a camera restart. Partial visibility may produce misleading probabilities.
4. First stand still: raw argmax will still name an action. At default thresholds the main panel may show no action,
   but a confident false positive is possible. Confirm you understand that distinction before tuning.
5. Work through the metadata-ordered grid: **pick up; throw; sit down; stand up; clapping; cheer up; hand waving;
   kicking something; hopping; jump up; point to something; nod head / bow; salute; put palms together; cross hands
   in front; staggering; falling down**. Use safe simulations for kicking/falling; a genuine fall is unnecessary.
   Perform each action clearly over roughly 2 seconds, then pause and watch the raw distribution and history. Brief
   actions may fail three-prediction confirmation; that is useful inspector feedback, not a hidden model class.
6. Compare known confusion pairs. Change one tuning parameter at a time; note raw top versus accepted action and
   validity. The sliders are experimental and do not persist. Do not interpret confidence as calibrated accuracy.
7. Leave the frame and return, stop/restart the camera, and test partial-body views. Missing/stale input should
   remove current acceptance, new sessions should recollect history, and the puppet should remain functional.

## Implementation file inventory

Added:

```
src/perception/bodyActions/model/contract.ts
src/perception/bodyActions/model/metadata.ts
src/perception/bodyActions/model/features.ts
src/perception/bodyActions/model/prediction.ts
src/perception/bodyActions/model/decision.ts
src/perception/bodyActions/runtime/BodyActionRuntime.ts
src/perception/bodyActions/runtime/OnnxBodyActionBackend.ts
src/components/diagnostics/BodyModelTab.tsx (+ live/LivePredictions.tsx, console/; see docs/ui/developer-ui.md)
public/body-action.worker.mjs
scripts/setup-onnx.mjs
research/body-actions/training/browser_input_fixture.py
research/body-actions/training/test_browser_input.py
tests/bodyActions/bodyActionInput.test.ts
tests/bodyActions/bodyActionDecision.test.ts
tests/bodyActions/bodyActionRuntime.test.ts
tests/bodyActions/bodyActionBackend.test.ts
tests/fixtures/body-actions/browser-input.json
tests/fixtures/body-actions/browser-logits.json
tests/browser/bodyActions.spec.ts
playwright.config.ts
docs/perception/body-action-browser.md
```

Modified:

```
src/perception/compatibility.ts
src/perception/adapters/CanonicalObservationBuffer.ts                    (ownership comment only)
src/components/MotionCaptureApp.tsx
src/components/diagnostics/MLFoundationInspector.tsx                 (obsolete no-model wording)
src/app/globals.css
tests/architecture.test.ts
package.json
package-lock.json
eslint.config.mjs
.gitignore
README.md
research/body-actions/docs/body-action-lstm-onnx.md
```

Generated local runtime assets: `public/onnxruntime/{ort.wasm.min.mjs,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm}`.
These are copied from the pinned dependency and ignored, just like the existing MediaPipe runtime assets.
The supplied production `.onnx` and metadata have not been modified.

## Recorded verification (2026-09-30)

- TypeScript: **471 tests passed in 30 files** (input/metadata/decision/scheduler/worker transport plus existing suites).
- Python: **43 tests passed**, including preprocessing parity, notebook feature parity and existing synthetic ONNX export tests.
- Chrome: **7 browser tests passed**; the 3 observer/recovery tests passed again after final lifecycle changes.
- Browser-versus-Python CPU logit maximum difference: **1.9073486328125e-6** over the four smoke cases, below 1e-4.
- Measured worker inference in that Chrome run: **0.6–1.0 ms** for those cases on this machine; this is not a webcam performance benchmark.
- Typecheck: passed. Production build: passed, static `/` route generated.
- Lint: zero errors; one pre-existing unused `features` warning at `research/body-actions/dataset/export-features.ts:104`.
- Real webcam action accuracy, confidence calibration, and other browser/hardware performance remain for manual evaluation.

### Model-input diagnostics extension verification (2026-09-30)

- TypeScript: **501 tests passed in 31 files**, including nine new reduction/source tests and the new asynchronous
  history snapshot regression; existing history/decision tests remain green.
- Chrome: **3 focused tests passed** (`Prediction History|observer replay`), covering full/partial validity,
  historical source bounds, decision explanations and Pause/Resume/Clear. The new partial-window replay retains
  left ankle 12/30 and right ankle 0/30 after a later window recovers to 30/30.
- Typecheck and production build passed. Lint: zero errors, the same pre-existing unused `features` warning above.
- Visually checked `test-results/model-input-diagnostics.png`, including counts, indicators, motion and pair coverage.
- This extension changes observability only; these synthetic tests do not identify the cause of live false predictions.
