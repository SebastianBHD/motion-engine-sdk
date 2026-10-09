# Phase 1.25 — Tracking fidelity & ML-ready observation

Scope: the sensor/observation layer only. No recognition, no ML, no puppet behaviour change.

```
Webcam → [one pinned VideoFrame] → Pose + Hand landmarkers → MediaPipeAdapter
       → RawTrackingFrame (+ hand detection / quality / track, frameIndex, sessionId, step diagnostics)
       → MotionNormalizer → MotionObservation (unsmoothed; published)
            ├─ MotionSmoother → MotionFrame → puppet            (unchanged)
            └─ future ML branch (not implemented)
```

## 1. Raw hand signals available from MediaPipe

`@mediapipe/tasks-vision@1.0.1`, `HandLandmarkerResult`:

| Field | Content | Used |
| --- | --- | --- |
| `landmarks[h][21]` | normalized image x, y (+ relative z) | x, y → `RawKeypoint.image` |
| `worldLandmarks[h][21]` | meters, hand-centered, camera axes | → `RawKeypoint.world` (canonical axes) |
| `handedness[h][0]` | `categoryName` "Left"/"Right" + `score` | → `HandDetection.classifierSide` (swapped to anatomical) + `classifierScore` |

Not provided: per-landmark visibility/presence for hands, and a hand presence score. A hand that is returned
passed the detection/presence/tracking thresholds (0.5 each), so "present" is binary.

## 2. Measured vs derived

| Value | Kind |
| --- | --- |
| hand landmark image/world coordinates, classifier side label, classifier score | **measured** (provider) |
| body landmark coordinates + visibility | **measured** |
| `HandQuality` (finite, palmScale, imageSize, outsideCount, truncated, severelyTruncated, tooSmall, geometryOk, valid, issues) | **derived**, deterministic (`tracking/handQuality.ts`) |
| `HandTrackInfo` (trackId, sideMethod, trackAgeFrames, sideSwitched), `RawHand.side` | **derived**, deterministic (`tracking/HandSideTracker.ts`) |
| `HandObservation.meta.anchor` | **derived** (`MotionNormalizer`) |
| `RawTrackingFrame.diagnostics` | **measured** timings |

Hand keypoint `confidence` stays `1` for backward compatibility (the puppet branch reads it). It means
"belongs to a detected hand" and is explicitly NOT a measurement: `HandDetection.landmarkConfidenceAvailable = false`.
Consumers must use `quality.valid` and `detection` instead.

## 3–4. Anatomical side assignment and hysteresis (`tracking/HandSideTracker.ts`, logic v4)

All thresholds live in `src/tracking/trackingThresholds.ts` (engineering defaults, NOT calibrated).

Per frame:

0. **Body plausibility gate** (`assessBodyPlausibility`). Pose models hallucinate a full body with
   high-visibility landmarks inside a close-up hand (measured on real captures: shoulder visibility 0.98–1.00).
   Body evidence is used only if ALL hold (`BODY_PLAUSIBILITY`):
   both shoulders visibility ≥ 0.5; shoulder width ≥ 0.08 image heights; no detected hand is larger than
   1.5 × shoulder width; the shoulders are not both inside a detected hand's bounding box.
   Rejection reasons: `noBody`, `shouldersNotVisible`, `bodyTooSmall`, `shouldersInsideHand`, `handTooLargeForBody`.
   Real regression fixtures: `tests/fixtures/tracker-frames/hand-only-*.raw.json`.
1. **De-duplication** (`handAssignment.ts`, `HAND_DUPLICATES`). Two detections are the same physical hand only if
   - image layouts are near-identical: mean per-landmark distance / hand size < 0.15, AND
   - wrist-relative 3D shapes are near-identical: mean per-landmark distance / palm scale < 0.15, AND
   - there is NO two-hands evidence: provider labels are opposite with both scores ≥ 0.8, or two tracks of
     different sides were just observed at that spot.
   Flat palms pressed together are nearly mirror-symmetric, so geometry alone cannot separate them from a
   duplicate — hence the label/temporal vetoes. Low-confidence opposite labels do not veto (classifier noise).
2. **Evidence** per side S: `E(S) = 1.0·bodyCost(S) + w_cls·classifierCost(S)` (plausible body only):
   - body hand points of S = wrist + index/pinky/thumb knuckles with visibility ≥ 0.5; `d_S` = smallest image
     distance from them to the hand's PALM points (wrist, thumb CMC, 4 MCPs);
   - both sides: `bodyCost(S) = d_S / (d_L + d_R)`; one side only: `near = min(1, d_S / R)`,
     `R = max(0.08, 0.75 × hand image size)`, `bodyCost(S) = near`, `bodyCost(other) = 1 − near`;
   - `classifierCost(S) = 1 − p` if the anatomical label is S, else `p`; `w_cls = 0.5` alone, `0.2` with body evidence;
   - no evidence → image side of the unmirrored frame. Costs are exposed as `track.sideCost`.
3. **Matching** to live tracks (timeout 500 ms, gate 0.25): exhaustive 2×2 on wrist distance + 0.05 when the
   detection's evidence prefers the other side (tie-break when hands overlap).
4. **Hysteresis**: a track keeps its side unless evidence prefers the other by ≥ 0.15 for 3 consecutive frames.
5. **Joint resolution**: two hands never share a side (track-break cost 1.0).

Per-frame diagnostics (`RawTrackingFrame.handAssignment`, copied to `MotionObservation`): provider detections,
duplicates removed, overlapping pairs kept, body gate result + reason + shoulder width.

**Resets:** new session on every tracking start/stop; tracks expire after 500 ms.
**Crossing / contact:** body wrists (when plausible) cross with the hands; overlapping hands are kept by the
label/temporal vetoes and matched with the side tie-break (tested through approach → contact → separation).
**Mirroring:** unmirrored image coordinates only.
**Puppet branch:** when a physical hand (same `trackId`) moves to the other side, `MotionSmoother` drops the
copy held on the old side immediately.

## 5. Hand quality / validity (`tracking/handQuality.ts`)

| Rule | Constant | Effect |
| --- | --- | --- |
| all image + world coordinates finite | — | `finite`, else `nonFinite` → invalid |
| palm scale = mean wrist→{index,middle,ring,pinky} MCP (world) | 0.02–0.25 m | else `palmScaleOutOfRange` → invalid |
| index MCP ↔ pinky MCP ≥ 0.15 × palm scale | `MIN_PALM_SPREAD_RATIO` | else `palmCollapsed` → invalid |
| every finger segment ≤ 2 × palm scale | `MAX_SEGMENT_TO_PALM_RATIO` | else `segmentImplausible` → invalid |
| any landmark outside the image | — | `truncated` (still valid) |
| a palm landmark (wrist, thumb CMC, 4 MCPs) outside, or ≥ 5 landmarks outside | `SEVERE_OUTSIDE_COUNT` | `severelyTruncated` → invalid |
| bounding-box diagonal / image height < 0.03 | `MIN_IMAGE_SIZE` | `tooSmall` → invalid |

`geometryOk = finite ∧ palm checks ∧ segment check`; `valid = geometryOk ∧ ¬severelyTruncated ∧ ¬tooSmall`.
All rules are shape-independent (tested: an open hand and a curled hand are both valid with the same palm scale).

## 6. Pose/hand synchronization

Before: both landmarkers read the live `<video>`; a new frame could be presented between the two calls.
Now: `tracking/frameCapture.ts` pins the presented frame as a WebCodecs `VideoFrame` (no pixel copy),
passes the SAME object to pose and hands, and always `close()`s it (also on errors).
Fallback to the live element when `VideoFrame` is unavailable or fails; reported per step as
`diagnostics.sharedImage`. Option `shareFrame` (default true) in `tracking/mediapipe/config.ts`.
Measured cost: capture ≈ 0 ms; no measurable latency or throughput change (see PR report).

## 7. MotionObservation (`motion/types/MotionObservation.ts`)

"What the tracker + normalizer observed at this moment": canonical axes, pelvis-relative body, hands placed in
body space, **no smoothing, no hold/fade, no placeholders** (unobserved parts are `null`).

**Hand placement** (`motion/normalization/handAnchoring.ts`, thresholds `HAND_ANCHORING`). The hand model's 3D
landmarks are hand-centred (shape only); the body model's 3D wrist is often displaced when the hands are near the
camera/face (two hands touching in the image appeared ~0.3 m apart). The hand is therefore placed from its precise
IMAGE position: `mpp = |shoulder line (world x,y)| / |shoulder line (px)|`, shoulder depth `D = focalPx·mpp`,
perspective factor `(D − Δz)/D` (clamped 0.3–1.5), `anchor.xy = shoulderCentre.xy + imageOffset·mpp·factor`,
`anchor.z` = body wrist depth. Requires both shoulders visibility ≥ 0.5; otherwise falls back to the body wrist.
`meta.anchor`: `imageProjected` · `bodyWrist` · `lastReliableWrist` · `neutralWrist`. The smoother filters each
hand's own anchor (not the body wrist), and the puppet's hand IK targets the hand wrist when a hand is observed.

```ts
MotionObservation { timestamp; frameIndex; sessionId; body: BodyPose | null; root: RootMotion | null;
                    leftHand: HandObservation | null; rightHand: HandObservation | null;
                    diagnostics?: { captureMs; poseMs; handMs; totalMs; sharedImage } }
HandObservation = HandPose & { meta: { side; detection; quality; track; anchor } }
```

Body confidences are the tracker's visibility; the shared reliability rule is
`isReliableBodyJoint` (visibility ≥ 0.5, `motion/observationValidity.ts`) — applied on top, never baked in.
`MotionPipeline.step(raw)` returns `{ observation, frame }`; `MotionStore` publishes `motion`, `observation`, `raw`.
`MotionFrame` is unchanged and remains the puppet branch.

## 8. Timing / session semantics

- `sessionId`: new on every `TrackingRuntime.start()` (`s<time36>-<n>`); nothing temporal crosses it
  (hand tracks, normalizer anchors, smoother, diagnostics reset).
- `frameIndex`: 0, 1, 2 … per session in processing order (camera frames skipped while busy are not numbered).
- `timestamp`: capture time of the video frame (ms, `performance.now()` clock).

## 9. Information intentionally preserved for future ML

- All 21 hand landmarks per hand with the hand model's exact 3D shape and orientation (translation only replaced):
  enough geometry to distinguish open palm, fist, thumb up/down, pointing, victory, OK, middle finger, horns, shaka —
  none of which is recognized here.
- Classifier label + score, quality, track continuity, anchor, per-step timing, shared-image flag.
- The full body observation (32 entries incl. ears/eyes/nose for head orientation, knuckles, heels, toes) and root.
- Image-space keypoints remain in `RawTrackingFrame` (for re-deriving quality/side decisions).

## 10. Known remaining limitations

Expected monocular limitations: depth ambiguity (z is a learned estimate); occlusion; motion blur; fingers
hidden behind each other (landmarks still produced, plausibly invented); hands too small in frame (flagged
`tooSmall`); body joints outside the frame (MediaPipe still predicts them with low visibility); hallucinated
landmarks (e.g. a body invented inside a close-up hand — visible as low-visibility joints); hand-side ambiguity
while crossing without reliable body wrists; **no true per-hand-landmark confidence**.

Implementation limits: hand anchor position is only as good as the body wrist (`meta.anchor` says which);
hand-side decisions use image space only; diagnostics are per page session and not persisted.
If the provider returns only ONE detection for two overlapping hands (MediaPipe can merge them), nothing
downstream can recover the second hand. A true detector duplicate that receives confident OPPOSITE labels
would be kept as two hands (visible as "overlapping pairs kept" in the inspector).
All thresholds are uncalibrated defaults (`trackingThresholds.ts`) pending real recordings.
