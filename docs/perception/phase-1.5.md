# Phase 1.5 — ML foundation (contract v1)

Scope: a deterministic, versioned, source-independent representation of body and hand motion, plus the
shared temporal + normalization preprocessing that turns it into model-ready tensors.
**No model, no classifier, no dataset code.** Code: `src/perception/`. Fixtures: `tests/fixtures/preprocessing-v1/`. Tests: `tests/perception/`.

```
MotionObservation (unsmoothed; never MotionFrame)
   │  src/perception/adapters/runtimeBodyAdapter.ts, runtimeHandAdapter.ts     ← the only ML code that knows the runtime
   ▼
CanonicalBodyFrame / CanonicalHandFrame (per timestep, source-neutral)   ← a future NTUAdapter produces the same
   │  temporal/sequence.ts   split by sequence → prepare (sort, dedupe)
   │  temporal/grid.ts       30 Hz grid anchored at the sequence's first sample
   │  temporal/resampler.ts  per-channel linear interpolation, max gap 150 ms, no extrapolation
   │  temporal/windowing.ts  T timesteps, model stride s
   ▼
preprocessing/bodyNormalization.ts, handNormalization.ts   (float64 math)
   ▼
float32 tensors + binary masks (tensors.ts, windows.ts)
```

Versions (`src/perception/versions.ts`): `BODY_SCHEMA_VERSION = 1`, `HAND_SCHEMA_VERSION = 1`, `PREPROCESSING_VERSION = 1`.
All constants: `src/perception/constants.ts` (mirrored in `tests/fixtures/preprocessing-v1/contract.json`).

---

## 1. Coordinates

Canonical axes of the motion domain (`motion/canonicalCoordinates.ts`): right-handed, meters,
**+X = subject's anatomical left** (camera's right in an unmirrored image), **+Y = up**, **+Z = toward the camera**.
Axes are camera-aligned (they do not turn with the body). A canonical frame's ORIGIN is source-defined
(runtime: pelvis/hip midpoint; NTU: camera) but shared by the body and hands of the same timestep.

## 2. CanonicalBody V1 (15 joints)

| i | joint | runtime source | NTU (future, Kinect v2 1-based) |
|---|---|---|---|
| 0 | pelvis | (leftHip + rightHip)/2 | mean(HipLeft 13, HipRight 17) |
| 1 | shoulderCenter | (leftShoulder + rightShoulder)/2 | mean(ShoulderLeft 5, ShoulderRight 9) |
| 2 | head | (leftEar + rightEar)/2 | Head 4 |
| 3–5 | leftShoulder, leftElbow, leftWrist | same names | 5, 6, 7 |
| 6–8 | rightShoulder, rightElbow, rightWrist | same names | 9, 10, 11 |
| 9–11 | leftHip, leftKnee, leftAnkle | same names | 13, 14, 15 |
| 12–14 | rightHip, rightKnee, rightAnkle | same names | 17, 18, 19 |

Parents: `[-1,0,1,1,3,4,1,6,7,0,9,10,0,12,13]` (pelvis root; shoulderCenter → head/shoulders; pelvis → hips).

Per joint: `{ position, confidence, valid }`. **`valid` is the only signal preprocessing reads**; `confidence`
is source metadata and never a model input (MediaPipe visibility vs Kinect TRACKED/INFERRED vs "none" for hands
would let a model identify the sensor). Derived joints: `valid = all sources valid`, `confidence = min`.
Per frame also: `translation` (see §4) and `rejectedReason` (metadata).

**Why these 15.** Checked against the target actions: wave, clap, point, salute, palms together, cross hands/arms,
arm circles/swings, stretch → shoulder/elbow/wrist chains relative to head/shoulderCenter; jump, hop, sit, stand,
squat, run in place → hips/knees/ankles + root channel; kick, side kick → hip/knee/ankle; bow → pitch of the
shoulderCenter→pelvis/head axis (pitch is preserved). Omitted on purpose: feet/toes/heels (Kinect `Foot` ≠ MediaPipe
toe/heel; ankles carry kicks), body-model hand points (Kinect HandTip/Thumb ≠ MediaPipe knuckles — fine hand state is
CanonicalHand's job), eyes/nose (no NTU counterpart). **Weakly represented by any 15-joint skeleton:** head shake
(rotation about the neck barely moves a single head point) and nod (small head displacement). Both sources share that
limitation; runtime head orientation remains available in MotionObservation if a later schema needs it.
`shoulderCenter` is identically 0 after normalization (it is the origin) but kept as the graph hub.

## 3. CanonicalHand V1 (21 joints)

Order: `wrist, thumbCmc, thumbMcp, thumbIp, thumbTip, indexMcp…Tip, middleMcp…Tip, ringMcp…Tip, pinkyMcp…Tip`
(parents `[-1,0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19]`). Per frame: anatomical `side`, `valid`
(whole hand — MediaPipe has no per-landmark confidence), `joints[21] | null`, `placedInBodyFrame`, `trackId`.

## 4. Runtime adapters (`MotionObservation → canonical`)

Body (`canonicalBodyFromObservation`):
- no body, or the tracker's plausibility gate says the body is not a real person
  (`handAssignment.body.reason ∈ {bodyTooSmall, shouldersInsideHand, handTooLargeForBody}`) → every joint and the
  translation invalid. Required: pose models hallucinate a full body inside a close-up hand with visibility ≈ 1.0
  (real captures `tests/fixtures/tracker-frames/hand-only-*.raw.json`; one has a plausible 0.31 m shoulder width).
- measured joint valid ⇔ finite ∧ visibility ≥ 0.5 (`RUNTIME_BODY_MIN_VISIBILITY`, same as `isReliableBodyJoint`).
- pelvis, shoulderCenter, head recomputed from hips / shoulders / ears (not from the normalizer's derived joints).
- `translation = RootMotion.position` (camera-relative hip midpoint; the observation's origin IS the hip midpoint,
  so `absolute(joint) = joint + translation`). Valid ⇔ `root.confidence ≥ 0.5`
  (`root.confidence = min(hips, shoulders visibility)` — no root without visible hips).

Hand (`canonicalHandFromObservation(obs, side)`):
- joints by NAME from the observation (the tracker's exact shape/orientation; translation from the normalizer).
- `valid ⇔ present ∧ finite ∧ meta.quality.valid`.
- `placedInBodyFrame ⇔ anchor ∈ {imageProjected, bodyWrist} ∧ body present ∧ body not rejected`.
  `lastReliableWrist` / `neutralWrist` are remembered / placeholder positions → no body-relative wrist.
- `trackId = meta.track.trackId` (interpolation never joins two tracks).

## 5. Temporal pipeline

1. **Split** samples by `sequenceId` (runtime `sessionId`). Nothing temporal crosses sequences.
2. **Prepare** each sequence: drop non-finite timestamps; stable sort by timestamp; equal timestamps → keep the
   LAST in input order.
3. **Grid**: `gridTimeMs(anchor, k) = anchorMs + (k * 1000) / 30` (float64, this exact expression);
   `anchorMs` = timestamp of the sequence's first (earliest) sample. `lastGridIndexAtOrBefore(anchor, t)` = largest
   k ≥ 0 with `gridTimeMs(anchor, k) ≤ t` (−1 if none).
4. **Resample** each channel independently (body: each of the 15 joints and the translation; hand: the whole hand)
   at grid time t:
   - `i0` = latest sample with `ts ≤ t` whose channel is valid; `i1` = earliest with `ts ≥ t` and valid;
   - valid ⇔ both exist ∧ `ts[i1] − ts[i0] ≤ 150` ms (`MAX_INTERPOLATION_GAP_MS`, inclusive)
     ∧ (hands) `trackId[i0] === trackId[i1]`;
   - `α = (t − ts[i0]) / (ts[i1] − ts[i0])`, α = 0 when i0 = i1; `v = v0 + (v1 − v0) · α` per component
     (positions and confidences); hands: `placedInBodyFrame = placed[i0] ∧ placed[i1]`, `trackId = trackId[i0]`;
   - otherwise invalid (position 0, confidence 0). No extrapolation, no bridging of long gaps.
   150 ms bridges one dropped step at 15 Hz / two at ~25 Hz (runtime runs ~18–30 Hz), never a real occlusion.
5. **Window** `{length T, stride s}` ending at grid index e: indices `e − (T−1)s, …, e − s, e` (oldest first); does
   not exist if the first index < 0. Effective model rate `30/s` Hz; nominal duration `T·s·1000/30` ms; first-to-last
   span `(T−1)·s·1000/30` ms. Example `{30, 2}` = 15 Hz, 2 s. The canonical rate never changes per model.

Live use: `CanonicalObservationBuffer` (per session, pruned to `retentionMs`) produces bit-identical windows to an
offline pass over the whole session (tested), as long as `span + 1000/30 + 150 ≤ retentionMs`.

## 6. Body normalization (one window of T resampled frames)

Notation: `L_t, R_t` shoulders, `O_t` shoulderCenter, `τ_t` translation, `X_tj` joints.

1. **Scale** samples: t with `L_t, R_t` valid and `w_t = |L_t − R_t| ∈ [0.15, 0.70]` m (3D ⇒ yaw-invariant).
   Window usable ⇔ `n ≥ ceil(0.5 · T)` (and n ≥ 1). `scale = median(w_t)`; even n → mean of the two middle values.
   Unusable ⇒ every tensor 0, every mask 0 (`reason = insufficientScaleSamples`).
2. **Yaw** (single rotation per window; pitch and roll are NOT normalized — bows/leans survive):
   `S = Σ_t (L_t − R_t)` over the scale samples in timestep order; `h = sqrt(S.x² + S.z²)`.
   If `h ≥ 0.2 · n · scale`: `c = S.x / h, s = S.z / h`; else `c = 1, s = 0` (`yawEstimated = false`).
   `R(v) = (c·v.x + s·v.z, v.y, −s·v.x + c·v.z)` puts the mean shoulder line on +X; `yawRad = atan2(s, c)` metadata.
   The shoulder vector is anatomically signed, so a person seen from behind is turned to face +Z.
3. **Local pose, origin = shoulderCenter**: `P_tj = R(X_tj − O_t) / scale`;
   `mask_tj = usable ∧ valid(X_tj) ∧ valid(O_t)`; masked values are exactly 0.
4. **Root / global motion** (separate channel, same origin): `A_t = O_t + τ_t`, valid ⇔ usable ∧ valid(O_t) ∧
   valid(τ_t). If ≥ 2 valid: `Ā = (Σ_valid A_t) / n` (timestep order), `root_t = R(A_t − Ā) / scale`,
   `rootMask_t = valid`; otherwise all 0.

**Origin decision: shoulderCenter, not pelvis.** In webcam use hips are frequently out of frame; MediaPipe still
emits them (low visibility) and its world origin IS the hip midpoint, so pelvis-relative data silently depends on
hallucinated hips. A shoulderCenter origin keeps every upper-body action (wave, clap, point, salute, cross arms,
palms together, stretch) fully usable with upper-body framing, while hips/legs remain in the tensor whenever
valid. Lower-body actions lose nothing: their global motion is in the root channel and leg geometry is relative to
the shoulders. Mean-centred root (not first-frame-referenced) is independent of which frames are missing.

**Scale decision: median 3D shoulder width per window** (shoulders are the most reliably visible pair in webcam
framing; median over the window avoids per-frame jitter; 3D width does not shrink when the person turns).

## 7. Hand normalization

Input 21 points `p_i` (canonical order) and anatomical side.
1. `d_i = M (p_i − p_0)`, `M = diag(−1, 1, 1)` for LEFT hands (reflection BEFORE the basis; implemented as
   `x → 0 − x`), identity for right. **Canonical handedness = right.**
2. `s = (|d_5| + |d_9| + |d_13| + |d_17|) / 4`; require `s ≥ 1e-6`.
3. `y_h = d_9 / |d_9|` (require `|d_9| ≥ 0.25 s`); `a = d_5 − d_17`; `a⊥ = a − (a·y_h) y_h` (require `|a⊥| ≥ 0.15 s`);
   `x_h = a⊥ / |a⊥|`; `z_h = x_h × y_h`. For a right hand: x → index side, y → fingers, **z = palm normal, out of the
   palm**. The basis is a proper rotation for every hand because the reflection happened first.
4. `local_i = (d_i·x_h, d_i·y_h, d_i·z_h) / s` → `[21, 3]`, wrist = 0, middle MCP on +Y.
5. **Orientation 6D** = `(x_h, y_h)` in camera-aligned canonical axes (mirrored world for left hands) → `[6]`
   (continuous, no quaternion sign ambiguity, no Euler singularities; `z_h = x_h × y_h` recoverable).
   Not yaw-normalized, so it exists without a body. Local shape is rotation-invariant; the same hand turned
   upside down has identical `local` and opposite `x_h` — that distinction is carried by the orientation.
6. **Body-relative wrist** (windows only), with the BODY window's `(O_t, scale, c, s)`:
   `wrist_t = M · R(p_0 − O_t) / scale` (reflection AFTER yaw ⇒ across the body's sagittal plane);
   `wristMask_t = handMask_t ∧ placedInBodyFrame_t ∧ body usable ∧ valid(O_t)`.
Degenerate/non-finite geometry ⇒ `handMask = 0`, all outputs 0. Mirror equivalence is exact (fixture
`hand-left-mirrored-frame` ≡ `hand-right-frame`). Mislabelled chirality flips `local.z` (tested).

## 8. Tensor contracts (float32, row-major, masks 1.0 / 0.0)

| input | one sample (TS) | model (batched) |
|---|---|---|
| body `positions` | `[T, 15, 3]` | `[B, T, 15, 3]` |
| body `mask` | `[T, 15]` | `[B, T, 15]` |
| body `root` | `[T, 3]` | `[B, T, 3]` |
| body `rootMask` | `[T]` | `[B, T]` |
| hand frame `local`, `orientation`, `handMask` | `[21, 3]`, `[6]`, `[1]` | `[B, 21, 3]`, `[B, 6]`, `[B, 1]` |
| hand window `local`, `orientation`, `handMask`, `wrist`, `wristMask` | `[T,21,3]`, `[T,6]`, `[T]`, `[T,3]`, `[T]` | + leading `B` |

Masked entries are exactly 0 **and** flagged by the mask — a joint at the origin is distinguishable from a missing
joint. Body and hand inputs are separate contracts (separate models + late fusion later). No velocities, bone vectors
or angles are precomputed: the model graph derives them (smaller TS/Python parity surface).

## 9. Model compatibility (`src/perception/compatibility.ts`)

A future ONNX model ships a JSON sidecar: `modelId, modelVersion, task (bodyWindow | handFrame | handWindow),
bodySchemaVersion, handSchemaVersion, preprocessingVersion, canonicalRateHz, modelStride, windowLength,
windowDurationMs, bodyJointOrder, handJointOrder, inputs{name: {shape, dtype}}, outputLabels, decisionThreshold,
onnxOpset, modelHash, trainingMetadata`. `checkModelCompatibility` rejects any version / rate / joint-order /
shape / dtype mismatch. Output labels should include a rejection class (neutral / none); nothing in this pipeline
assumes a window contains an action.

## 10. Versioning policy

Bump `BODY_SCHEMA_VERSION` for body joint set/order/derivation/validity changes; `HAND_SCHEMA_VERSION` for hand
joint set/order/validity; `PREPROCESSING_VERSION` for anything in §5–§8 or `constants.ts` (grid, gap rule, window
semantics, origin, scale, yaw, root reference, reflection, palm basis, orientation representation, masks). Then
regenerate fixtures into a NEW `tests/fixtures/preprocessing-v<N>/` directory. A fixture diff without a bump is a bug; the parity test
fails on any single-bit change.

## 11. Numerics and Python parity

All intermediate math is float64 with the explicit operations above (`sqrt(x²+y²+z²)`, division not reciprocal
multiplication, sums in index/timestep order, `c, s` from the vector — no trig on the hot path); tensors are cast to
float32 once (round-to-nearest-even, same as NumPy `astype(float32)`). No randomness, no clocks (architecture-tested).
Expected parity: float32 outputs within `1e-6` absolute (libm/summation-order differences are ~1 ulp of float64),
float64 metadata (`scale`, `yawCos`, …) within `1e-12` relative, masks and grid indices exact.
Training-only augmentation (random yaw, joint dropout, noise, time warp, synthetic occlusion) is NOT part of this
pipeline; it belongs in the Python training code, applied to canonical frames before this preprocessing.

## 12. Fixtures

`tests/fixtures/preprocessing-v1/*.json`: `{ fixture, kind, description, versions, input, expected }` with kinds
`bodyWindow` (input: `anchorMs, endIndex, spec, frames`), `bodySequences` (offline procedure: split → prepare →
anchor = first sample → window at `lastGridIndexAtOrBefore(anchor, last)`), `handFrame`, `handWindow`
(`bodyFrames` null ⇒ no body relation). Inputs are rounded to 6 decimals and `expected` is computed from the
serialized input. See `tests/fixtures/preprocessing-v1/README.md`.

## 13. Known limitations

- **Monocular depth**: z of body joints and of the root (pinhole guess from torso length and an assumed 65° FOV) is a
  learned/approximate estimate; after yaw rotation depth noise leaks into x of turned bodies. Kinect depth is real →
  domain gap. Consider dropping or down-weighting root z in training.
- **No root without hips**: runtime root requires visible hips (root confidence = min(hips, shoulders)). Upper-body
  framing ⇒ `rootMask = 0` (honest; lower-body actions are not visible then anyway).
- **Missing shoulders** ⇒ that timestep has no local frame (fully masked); a window needs ≥ 50 % valid shoulder samples.
  Side views where one shoulder is occluded may lose frames.
- **Joint definitions differ** between sources (ear-midpoint vs Kinect Head; MediaPipe vs Kinect shoulder/hip
  placement); body proportions after shoulder-width scaling will not match exactly.
- **Hallucination**: MediaPipe invents low-visibility joints (masked) and occasionally high-visibility bodies (gated
  only when the tracker's plausibility gate catches them); Kinect INFERRED joints are a different failure mode.
- **Yaw**: back-facing people are often left/right-swapped by pose models; a vertical shoulder line has no yaw.
- **Hands**: fingers hidden behind each other are still produced (invented) by the tracker; validity is per hand;
  palms pressed together / crossed hands depend on Phase 1.25 side tracking; orientation is camera-relative (not
  body-yaw-relative).
- **Thresholds** (150 ms, 0.15–0.70 m, 50 %, 0.2, 0.25, 0.15) are engineering defaults, not calibrated on data.
