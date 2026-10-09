# Phase 1 — Implementation Plan

Written before implementation, after inspecting the (empty) repository, the
installed packages and the official MediaPipe documentation.

## Verified facts (September 2026)

| Item | Finding |
| --- | --- |
| Packages | `next@16.3.6`, `react@19.2`, `three@0.186`, `@react-three/fiber@9.8` (peer `react <19.4`), `@mediapipe/tasks-vision@1.0.1`, `vitest@5` |
| MediaPipe API | `FilesetResolver.forVisionTasks(wasmPath)`, `PoseLandmarker.createFromOptions` / `HandLandmarker.createFromOptions`, `runningMode: "VIDEO"`, `detectForVideo(video, timestampMs)` (synchronous, timestamps must increase), `delegate: "GPU" \| "CPU"` |
| Pose output | `landmarks` (normalized image x,y ∈ [0,1], z relative depth) and `worldLandmarks` — **meters, origin at hip midpoint**, axes follow the image (x right, y down, z away from camera) plus per-landmark `visibility` |
| Hand output | `landmarks`, `worldLandmarks` — **meters, origin at the hand's geometric center** (a *different* origin from pose), `handedness` |
| Handedness | Official docs: *"handedness is determined assuming the input image is mirrored … If it is not the case, please swap the handedness output."* We feed **unmirrored** frames, so labels are swapped in the adapter; hands are additionally matched to the pose wrists by proximity. |
| Mannequin | three.js `Xbot.glb` (Mixamo rig): identity-rotation T-pose, faces +Z, left side at +X, 3 spine bones, neck, head, clavicles, full 4-bone chains for all 10 fingers, legs, feet, toes. Embedded animation clips are stripped at asset-prep time and never used. |

## Boundary

```
MediaPipe ──► tracking/mediapipe (index→name mapping, axis conversion, handedness)
          ──► RawTrackingFrame   (named keypoints, canonical axes, raw origins/scale, image coords)
          ──► MotionNormalizer   (pelvis origin, derived spine/neck/head, hands anchored to wrists, root)
          ──► TrackingContinuity (hold / fade / TRACKING·PARTIAL·LOST)
          ──► MotionSmoother     (One Euro per coordinate)
          ──► MotionFrame        (our contract; plain JSON)
          ──► MotionRetargeter   (pure math → RigPose of local quaternions)
          ──► HumanoidRig        (GLTFHumanoidRigAdapter → three.js bones)
```

Nothing after the adapter knows landmark indices, MediaPipe types or its coordinate conventions.
An automated architecture test enforces the import rules.

## Canonical coordinate system

Right-handed, meters, **+X = subject's anatomical left**, **+Y = up**, **+Z = subject's forward (toward camera)**.
Same convention as glTF/VRM humanoids, so the X Bot rest pose needs no basis change.
Camera optical frame (x right, y down, z away) → canonical is `(x, −y, −z)`: a proper rotation, no reflection,
so chirality (left vs right hand) is preserved. Body joints are pelvis-relative; root translation is a separate,
explicitly approximate field.

## Retargeting approach

Rig-agnostic: rest frames are measured from the rig's own rest-pose joint positions using *the same geometric
definitions* as the target frames built from MotionFrame joints; `worldTarget = (F_target · F_rest⁻¹) · Q_restWorld`,
then `local = parentWorld⁻¹ · worldTarget`. Twist-free swing is used for hinge-like and finger bones. Confidence
blends each bone toward "rest relative to parent", then a rate-limited slerp removes snapping.

## Milestones

1 camera · 2 body tracking · 3 hand tracking · 4 adapter · 5 MotionFrame · 6 mannequin/rig adapter ·
7 upper body · 8 lower body · 9 fingers · 10 smoothing · 11 tracking loss · 12 debug/perf.

## Risks identified up front

- **Body vs hand coordinates** — different origins (hip center vs hand center); both meters and camera-aligned.
  Hands are translated so their wrist coincides with the body wrist; only directions drive bones.
- **Handedness** — swapped-label convention + proximity matching to pose wrists; tested.
- **Mirrored preview** — pure presentation transform in the overlay/video only; the pipeline has no mirror input.
- **Monocular depth** — z is a learned estimate; root depth from a pinhole guess is labelled approximate.
- **Rest pose / bone axes** — avoided by measuring rest directions from rig positions, never assuming bone axes.
- **Quaternion order** — Hamilton product, `a·b` = apply b then a (same as three.js); unit-tested.
- **Degenerate frames** (straight elbow, collinear points) — fallback to previous reference vector.
- **Fingers** — minimal-rotation swing per segment under a full hand frame; landmark noise → One Euro + clamps.
- **Jitter / latency** — One Euro (adaptive cutoff) instead of heavy EMA; parameters in the debug UI.
- **Tracking loss** — hold 250 ms, then confidence fades to 0 over ~1 s, bones slerp to rest; NaN guards everywhere.
- **Performance** — tracking loop outside React (requestVideoFrameCallback), metrics polled at 4 Hz, render
  loop reads the latest frame from a ref-backed store. Worker only if measurement shows main-thread blocking.
