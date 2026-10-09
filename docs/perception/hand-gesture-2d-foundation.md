# Hand-gesture 2D foundation (static contract v1)

Scope: a deterministic, versioned path from **two sources of 2D hand skeletons** to **one static feature
vector**. No model, no training, no manifests, no temporal windows. Design rationale:
[`hand-gestures-v1-design.md`](../../research/hand-gestures/docs/hand-gestures-v1-design.md); dataset facts: [`hagrid-v2-audit.md`](../../research/hand-gestures/docs/hagrid-v2-audit.md).

```
HaGRID annotation record                         RawTrackingFrame (live webcam)
21 × [x, y] per hand, image-normalized           hands[i].keypoints[name].image, image-normalized
   │ research/hand-gestures/hagrid/                         │ src/perception/adapters/runtimeHand2DAdapter.ts
   │ (geometric box association)                     │ (by keypoint name)
   ▼                                                 ▼
                    CanonicalHand2DFrame   (src/perception/canonical/canonicalHand2D.ts)
                                │  shared validity rule
                                ▼
            Preprocessing R1   (src/perception/handGestures/model/hand2DNormalization.ts, hand2DFeatures.ts)
                                ▼
                     Float32Array[92]   — static vector F, no time axis
```

- Both sources already provide a **21-point 2D hand skeleton in image-normalized coordinates** (HaGRID's
  landmarks are MediaPipe output on the photo; the runtime keeps MediaPipe's image landmarks in
  `RawTrackingFrame`). The two adapters only rename and select; they compute nothing the other side could not.
- **CanonicalHand2D is a data contract, not a neural network.** It exists so training and live inference
  run the *same* preprocessing on the *same kind* of numbers (parity by construction: one TypeScript
  implementation serves both the offline export and the browser).
- The existing **3D CanonicalHand path is unchanged** (MotionObservation → `runtimeHandAdapter` →
  `handNormalization`, `HAND_SCHEMA_VERSION`). The gesture branch never reads it, nor MotionFrame, world
  coordinates, depth or body pose.
- **F is static.** There is no temporal model, window, T or sampling rate in this design.

## Versions (`src/perception/versions.ts`)

| constant | covers |
|---|---|
| `HAND_2D_SCHEMA_VERSION = 1` | CanonicalHand2D fields, joint order, coordinate convention, validity rule + `HAND_2D` constants |
| `HAND_2D_PREPROCESSING_VERSION = 1` | R1 equations, slot assignment, pair block |
| `HAND_GESTURE_FEATURES_VERSION = 1` | layout / size / dtype / zero-and-mask semantics of F |

Independent of `HAND_SCHEMA_VERSION` (3D). Golden fixtures: `tests/fixtures/hand-r1-features-v1/` (bit-exact, see
`tests/handGestures/hand2DParity.test.ts`). The V1 body/hand fixtures in `tests/fixtures/preprocessing-v1/` are untouched.

## CanonicalHand2D v1

```ts
CanonicalHand2DFrame = { sampleId: string; hands: CanonicalHand2D[] }   // 0–2 hands, order meaningless
CanonicalHand2D      = { joints: Vec2[]; valid: boolean; invalidReason: Hand2DInvalidReason | null }
```

- `joints`: the existing 21 names, `CANONICAL_HAND_JOINTS` order (wrist, thumbCmc … pinkyTip).
- Coordinates: x / imageWidth (right), y / imageHeight (**down**), origin top-left of the **unmirrored**
  source image. Values outside [0, 1] are valid and never clamped.
- No z, confidence, handedness, anatomical side, track id, image size or body.
- Built only through `canonicalHand2D(joints)`, which applies the shared validity rule.

**Shared validity rule** (uses only the 21 points; identical for both sources), first failure wins:

| reason | condition |
|---|---|
| `wrongJointCount` | not exactly 21 joints |
| `nonFinite` | any missing / NaN / ±∞ coordinate |
| `palmScaleDegenerate` | s < `MIN_PALM_SCALE` = 1e-4 (s defined below; ≈ 0.1 px on 1080 px) |
| `palmAxisDegenerate` | \|p₉ − p₀\| < `MIN_LONG_AXIS_RATIO` (0.25) · s |

Runtime-only signals (tracker quality verdict, visibility, presence, 3D geometry, depth, body scale,
handedness score) are **not** used: they cannot be reproduced from an annotation.

## Adapters

**HaGRID** (`adaptHagridSample({ imageId, record, boxIndices })`, offline only, class-agnostic):
the caller names the 1 or 2 boxes a sample represents (gesture box, a chosen `no_gesture` box, or both boxes
of a two-hand gesture). Landmark sets are associated to boxes **geometrically** — never by index — with the
audited rules (`hagridAssociation.ts`): containment in the box grown by 5 % ≥ 0.8; best box by containment,
then IoU of the landmark extent, with required margins (0.25 containment or 0.1 IoU); two sets claiming one
box → both ambiguous; two sets with mean point distance < 0.1 × palm scale → duplicates. A requested box must
own exactly one non-duplicate set that passes the shared validity rule, otherwise the whole sample is rejected
(`noLandmarkSetForBox`, `ambiguousLandmarkSet`, `duplicateLandmarkSet`, `invalidHandGeometry`,
`malformedBox`, `malformedRecord`, `invalidBoxSelection`). A two-hand request with one usable hand is
rejected, never downgraded. Points are mapped to canonical order by name (`HAGRID_HAND_LANDMARK_NAMES`).

**Runtime** (`canonicalHand2DFromRawFrame(raw)`): every reported hand (≤ 2) becomes a CanonicalHand2D from
`keypoints[name].image`, by name. `side`, classifier handedness, world, confidence, track and quality are
ignored; preview mirroring never reaches `RawTrackingFrame`. `sampleId = "<sessionId>#<frameIndex>"`.
`RawTrackingFrame` coordinates are always finite (tracking-layer invariant: a non-finite provider value gets a
placeholder 0), so the source-neutral per-keypoint flag `RawKeypoint.imageFinite === false` marks such a
placeholder; the adapter restores NaN for it and the shared rule rejects the hand as `nonFinite` — the same
outcome as the equivalent defect in a HaGRID record (regression test in `runtimeHand2DAdapter.test.ts`).

## Preprocessing R1 (float64, stored once as float32)

Per valid hand, p_i image-normalized, i = 0…20:

```
d_i  = p_i − p₀                                         wrist centring
s    = (|d₅| + |d₉| + |d₁₃| + |d₁₇|) / 4                 palm scale, |v| = sqrt(x² + y²)
o    = d₉ / |d₉|                                        palm axis (wrist → middle MCP), image axes
o⊥   = (−o_y, o_x)                                      upright hand: o = (0, −1), o⊥ = (1, 0) = image right
l_i  = (d_i · o⊥, d_i · o) / s,  i = 1…20               local shape: +y wrist → middle MCP
orientation = (o_x, o_y)                                image axes, y down: fingers up ≈ (0, −1)
```

Slots: valid hands only. 1 valid hand → **slot A** (always; one encoding per single-hand sample).
2 valid hands → slot A = smaller wrist x, slot B = larger (tie: smaller wrist y, then input order).

Pair block (both slots valid), s̄ = (s_A + s_B)/2:

```
relWrist      = (p₀ᴮ − p₀ᴬ) / s̄                        image axes
logScaleRatio = ln(s_B / s_A)
relOrient     = (oᴬ·oᴮ, oᴬ_x oᴮ_y − oᴬ_y oᴮ_x)          cos, sin; +sin = clockwise on screen
pairMask      = 1
```

## Static vector F (confirmed size 92, float32)

| offsets | content | values |
|---|---|---|
| 0–39 | slot A shape: thumbCmc.x, thumbCmc.y, …, pinkyTip.y (20 joints × 2) | 40 |
| 40–41 | slot A orientation x, y | 2 |
| 42 | slot A mask | 1 |
| 43–82 | slot B shape | 40 |
| 83–84 | slot B orientation | 2 |
| 85 | slot B mask | 1 |
| 86–87 | pair relWrist x, y | 2 |
| 88 | pair logScaleRatio | 1 |
| 89–90 | pair relOrient cos, sin | 2 |
| 91 | pair mask | 1 |

43 + 43 + 6 = **92**. Empty slot / missing pair → all its values 0 (mask 0). Names of all 92 elements:
`HAND_GESTURE_FEATURE_NAMES`; offsets: `HAND_GESTURE_FEATURE_LAYOUT`.

Invariances (tested): translation and uniform scale → F unchanged; in-plane rotation → shape unchanged,
orientation rotates by the same angle; not invariant to anisotropic x/y scaling (unknown HaGRID source aspect —
handled later by augmentation, design §10).

## Transforms (deterministic mechanisms for future augmentation; never applied automatically)

- `mirrorCanonicalHand2DFrame`: x' = 1 − x, y' = y; validity re-evaluated; features recomputed (slots
  re-ordered by the flipped wrists). Effect on R1: local x and orientation x change sign; for two hands the
  slots swap, relWrist.y and logScaleRatio change sign, relWrist.x and relOrient are unchanged.
- `scaleCanonicalHand2DFrame(frame, { sx, sy, pivot? })`: p' = pivot + (sx·(x − pivot.x), sy·(y − pivot.y)),
  sx, sy > 0, ONE pivot for all hands (default: mean wrist) so relative geometry scales like a real aspect
  change. No range or distribution is chosen; runtime landmarks are never aspect-corrected.

## Debug

`hand2DDebugReport(frame)` (research/hand-gestures/inspect/hand2DDebug.ts) prints raw image-space points and the R1 local
shape side by side as ASCII, plus orientation and the pair block. CLI:

```
node research/shared/run-ts.mjs research/hand-gestures/inspect/inspect-hand2d.ts raw tests/fixtures/tracker-frames/hand-only-victory.raw.json [--mirror] [--sx 1.5 --sy 1]
node research/shared/run-ts.mjs research/hand-gestures/inspect/inspect-hand2d.ts hagrid annotations/val/no_gesture.json '#2' 0,1
```

## Tests

`tests/handGestures/hand2DFoundation.test.ts` (contract, validity, R1, layout, transforms), `hagridHand2DAdapter.test.ts`
(association cases + bounded real-file smoke test), `runtimeHand2DAdapter.test.ts` (real tracker frames, ignored
fields, **cross-source parity: the same points via RawTrackingFrame and via a HaGRID record give a bit-identical
F**), `hand2DParity.test.ts` (golden fixtures), `tests/architecture.test.ts` (dependency rules).
