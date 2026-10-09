# NTU RGB+D skeleton forensic audit (read-only)

Date: 2026-09-29. Scope: locate, validate, inventory and characterize the extracted NTU skeleton files.
Nothing was converted, moved or modified; no adapter / dataset / training code was written.

Reproduce (≈ 2 min on 10 cores, bounded memory — one file per worker at a time):
```
python3 research/body-actions/ntu/scan_skeletons.py --data nturgb+d_skeletons --out tmp/ntu_investigation   # 61 s, parent RSS 78 MB
python3 research/body-actions/ntu/deep_dive.py      --data nturgb+d_skeletons --scan tmp/ntu_investigation  # 47 s
```
Outputs here: `scan_summary.json` (global histograms/counters), `deep_dive.json`, `empty_files.txt`,
`files.csv.gz` (1 row/file), `bodies.csv.gz` (1 row/body track). The two `.csv.gz` are gitignored (regenerable).

---

## 1. Location

| | |
|---|---|
| path | `nturgb+d_skeletons/` in the repository root (the only folder with this name on the machine; no external volumes) |
| layout | **flat** — 56,880 files directly in the folder, 0 subdirectories |
| extensions | `.skeleton` only (56,880); no hidden / other files |
| size | 14,484,726,761 bytes of text (14.48 GB); 14 GB on disk |

⚠ The folder is **inside the repository** and was not gitignored — `/nturgb+d_skeletons/` has been added to `.gitignore`.
(The disk has only ~13 GiB free; nothing was copied.)

## 2. File-level verification

| check | result |
|---|---|
| `.skeleton` files | 56,880 |
| zero-byte / unreadable | 0 / 0 |
| unexpected files / extensions | 0 |
| duplicate names (incl. case-insensitive) | 0 |
| malformed names | 0 |
| size min / median / max | 133 B / 228,848 B / 1,529,005 B |
| encoding / line endings | pure ASCII, **CRLF** on every line, final newline present |
| byte-identical content | 43 groups / 119 files — **all are body-less files** (same header + `0` per frame); no real duplicate recordings |

## 3. Structural parse of ALL files

Strict parser `research/body-actions/ntu/ntu_format.py` (every count read, every frame/body/joint traversed, exact token counts, all
floats converted, nothing but blank lines allowed after the last frame). Self-tested on mutated copies in memory:
truncation (mid-line and at line boundaries), 11-token joints, 9-token body lines, frame count ±1, bad float and
trailing garbage are all detected.

| result | files |
|---|---|
| valid | **56,880 (100 %)** |
| invalid / truncated / malformed records / trailing content | 0 / 0 / 0 / 0 |
| joint count ≠ 25 | 0 (all 5,597,522 body records declare 25) |

Parse-error types: none. **Valid structure ≠ usable data** — see §6 (165 files have no body at all).

## 4. Inventory (from filenames; regex verified on all 56,880)

`^S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})\.skeleton$` — 0 non-matching.

| dimension | count | min–max | gaps |
|---|---|---|---|
| sequences | 56,880 (all distinct S,C,P,R,A tuples) | | |
| setups S | 17 | 001–017 | none |
| cameras C | 3 | 001–003 | 18,960 files each |
| subjects P | 40 | 001–040 | 360–5,760 files per subject (P007, P008 most) |
| replications R | 2 | 001–002 | 28,440 each |
| actions A | 60 | 001–060 | **exactly 948 files per action** |

Every setup covers all 60 actions with a setup-specific subset of subjects (4–14 per setup; table in `deep_dive`/CSV).

## 5. Version: **NTU RGB+D 60 (complete)**

Evidence: max action A060 (NTU 120 goes to A120), 40 subjects (120: 106), 17 setups (120: 32), 56,880 files = the
published NTU 60 sample count, a complete 17 × 3-camera × subject × 2 × 60 grid. Not NTU 120, not a subset.
Standard NTU 60 protocols are therefore available: cross-subject and cross-view (camera) splits.

## 6. Forensics

### 6.1 Raw hierarchy (verified)
```
frameCount
  bodyCount                                  (0..3 per frame observed)
    bodyID clippedEdges handLeftConfidence handLeftState handRightConfidence handRightState isRestricted leanX leanY trackingState   (10)
    jointCount                               (always 25)
      x y z depthX depthY colorX colorY orientationW orientationX orientationY orientationZ trackingState                     (12) × 25
```
No timestamps anywhere: time is the frame index only (Kinect v2 nominal 30 Hz — matches `CANONICAL_RATE_HZ`; dropped
frames cannot be detected). `bodyID` is a 64-bit Kinect tracking id. `isRestricted` is always 0.
Body `trackingState`: 2 on 5,596,341 records, **0 on 1,181**. `clippedEdges` ≠ 0 on 1.4 % of body records.

### 6.2 Joints: 25, Kinect v2 order (0-based; NTU docs are 1-based)
`0 SpineBase 1 SpineMid 2 Neck 3 Head 4 ShoulderLeft 5 ElbowLeft 6 WristLeft 7 HandLeft 8 ShoulderRight 9 ElbowRight
10 WristRight 11 HandRight 12 HipLeft 13 KneeLeft 14 AnkleLeft 15 FootLeft 16 HipRight 17 KneeRight 18 AnkleRight
19 FootRight 20 SpineShoulder 21 HandTipLeft 22 ThumbLeft 23 HandTipRight 24 ThumbRight`

Verified empirically with median bone lengths over ≈ 5.6 M frames (both endpoints Tracked): spine 0.29 / 0.215 m,
neck 0.075, head 0.13, clavicles 0.16 (L = R), upper arms 0.24 / 0.235, forearms 0.23 / 0.23, thighs 0.34 / 0.34,
shins 0.35 / 0.35, feet 0.115, pelvis→hip 0.075 — all anatomically plausible and left/right symmetric. Mean pose
relative to SpineBase has head on top, arms/legs on the expected sides. Orientation quaternions are unit-norm and
exactly zero for the leaf joints (Head, Feet, HandTips, Thumbs) — irrelevant for CanonicalBody.

The existing mapping in `src/perception/canonical/canonicalBodySpec.ts` (`NTU_KINECT_V2_SOURCE_JOINTS`, 1-based) matches this order.

### 6.3 Coordinate system and units
- **Meters, camera space**: z ∈ [0.06, 5.21] (p1 2.0, median 3.3, p99 4.4) = distance from the sensor, always > 0
  for non-zero joints; x ∈ [−3.6, 3.6], y ∈ [−2.7, 2.0].
- **Axes**: `ShoulderLeft.x < ShoulderRight.x` in 99.8 % of tracked frames on every camera, subjects face the sensors,
  and z grows away from the camera. **Labels are anatomical, not mirrored**: in one-hand actions the right-labelled hand
  moves more (hand waving 74 %, pointing 73 %, salute 84 %), and in kicking the right-labelled ankle moves more (77 %) —
  consistent with a mostly right-handed/footed population.
- ⇒ Kinect +X = subject's **right** when facing the camera, +Y up (camera), +Z away from the camera.
  **Canonical (+X anatomical left, +Y up, +Z toward camera) = (−x, y, −z)** — a proper rotation (180° about Y), exactly
  the conversion anticipated in `canonicalBodySpec.ts`, now confirmed.
- Axes are **camera-aligned, not gravity-aligned**: the median spine tilt (SpineBase→SpineShoulder vs camera +Y, + = top
  toward camera) per setup ranges from **−7° (S007) to +29° (S016/S017)**; S014–S017 ≈ 20–29°, S006–S009 ≈ −7…+5°.
  That is camera pitch (and height: SpineBase y median −0.88 … +0.20 m, distance 2.5–4.0 m per setup/camera).
- `depthX/Y` (512×424 depth image px) and `colorX/Y` (1920×1080 px) are 2D projections; `colorX` increases with x.
  Not needed for CanonicalBody.

### 6.4 View geometry (from shoulder-line yaw, 0° = facing the camera)
| | R001 | R002 |
|---|---|---|
| C001 | +30° | −30° |
| C002 | wide, mode +50° | **≈ 0° (frontal)** |
| C003 | **≈ 0° (frontal)** | mode −60° |

C001 is the middle camera; performers face C003 in R001 and C002 in R002. **Correction (verified in the NTU paper,
§3.1):** cameras sit at −45°, 0°, +45° and the performer faces the left or right camera, so C001 sees the 45° views and
C002/C003 see FRONT and ~90° PROFILE views; the ±50–60° shoulder-yaw readings of the profile views under-read them because
Kinect collapses the shoulders there. Preprocessing V1 removes yaw per window, so all three cameras produce comparable frontal-normalized bodies.

### 6.5 Tracking states
Joint records: Tracked 83.1 %, **Inferred 16.9 %**, NotTracked 0.006 % (9,033). Inferred is concentrated at the
extremities: HandLeft/Right ≈ 50 %, WristLeft/Right ≈ 37 %, Elbows ≈ 24 %, Shoulders ≈ 20 %, Knees 13 %, Ankles 18 %;
spine/hips/neck ≈ 0 %. Inferred positions are usable but noisier: forearm-length deviation from the track's tracked
median p50/p90/p99 = 2 / 6 / 9 cm with an Inferred endpoint vs 1 / 4 / 8 cm when both are Tracked.
⇒ Marking Inferred as invalid would erase over a third of all wrists — this is the adapter's biggest policy decision.

### 6.6 Missing / invalid / zero / non-finite
- xyz is **always finite**. The only non-finite values are literal `NaN` tokens (56,716) in the 2D projections:
  depthX/Y on 5,775 joint records, colorX/Y on 22,583.
- **xyz = (0,0,0)** on 5,775 joint records in 484 files; all but 8 of them have joint trackingState 0.
  3,266 NotTracked joints have non-zero (garbage) xyz.
- All 1,181 body records with **body trackingState 0** (in 484 files) contain zero joints (e.g. Neck, SpineShoulder),
  the rest being mostly Inferred → these body-frames should be treated as invalid.
- **165 files contain no body in any frame** (list: `empty_files.txt`; up to 59 in S008) — structurally valid, unusable.
- **377 further files** have frames with 0 bodies (26,849 empty frames in total, counting the empty files): 144 at
  the start, 161 at the end, 75 interior; 72 files miss ≥ 50 % of their frames.
  (The NTU authors distribute a "samples with missing skeletons" list, reportedly 302 files for NTU 60. It is not
  in this folder, so it was not used; compare with our 165 + 377 when available.)

### 6.7 Bodies per sequence
| | 1 body ID | 2 | 3 | 4 | ≥ 2 bodies in the same frame |
|---|---|---|---|---|---|
| A001–A049 (single-person) | 44,365 | 1,885 | 44 | 1 | 3–6 % of files per action |
| A050–A060 (two-person) | 449 | 9,581 | 374 | 16 | 95–98 % (A059: 80 %) |

- In the single-person actions, extra bodies are **not short flickers**: they cover ~100 % of the main track's frames
  (p10 ratio 0.998). In 2-ID files the **more-moving body is usually the spurious one** (median height 0.64 m vs 1.26 m
  for the other), so neither "longest track" (ties) nor "most motion" is a safe main-body rule by itself; a shape/spread
  filter (height vs width, joints spread) is needed first.
- Two-person actions: 449 files lose one person entirely; 390 have 3–4 IDs (ID switches or noise bodies).
- Body IDs almost never disappear and return (4 files).

### 6.8 Sequence lengths (frames @ 30 Hz)
min 26, p5 48, **median 76 (2.5 s)**, p95 149, p99 194, max 300.
Fraction shorter than 30 / 45 / **60** / 90 frames: 0.02 % / 2.5 % / **20 %** / 67 %.
Per-action medians span 49 (A040) … 163 (A014) frames. With the temporary `WINDOW_FRAMES = 60` at stride 1, a
Preprocessing V1 window (which does not exist when the sequence is shorter than the window span) would drop ~20 % of
sequences — the window length/stride choice must account for this.

### 6.9 Coverage
Balanced by design: 948 files per action, 18,960 per camera, 28,440 per replication; subjects are unbalanced
(360–5,760 files) and each setup uses its own subset of subjects. Empty files cluster in S008 (59 of 165); by action
the most affected are A012 (13), A009, A011 (10 each), A003, A013 (8 each) — no action loses more than 1.4 %.

## 7. What the future NTUAdapter must handle

1. **Parsing**: CRLF, 10-token body lines, 12-token joints, `NaN` in 2D fields (ignore them; use only xyz + trackingState).
2. **Time**: synthesize timestamps `frame_index × 1000/30` ms; one sequence per file (`sequenceId` = file stem).
3. **Axes**: canonical = (−x, y, −z); translation origin = camera (as foreseen in `types.ts`).
4. **Validity policy**: NotTracked → invalid; xyz = (0,0,0) → invalid; body trackingState 0 → whole body-frame
   invalid; **Inferred → decision needed** (keep as valid vs invalid vs experiment), see §6.5.
5. **Derived joints** from hips/shoulders (pelvis, shoulderCenter) as already specified; Head = Kinect Head.
6. **Empty files / frames**: exclude the 165 body-less files; frames with 0 bodies become invalid timesteps (Preprocessing
   V1's gap rule then handles them); decide a minimum-coverage rule for the 72 files with ≥ 50 % missing frames.
7. **Main-body selection / denoising** for single-person actions (spurious persistent bodies, §6.7) and **two-person
   policy** for A050–A060 (CanonicalBody V1 is single-body; excluding them or taking one actor is a later decision).
8. **Camera pitch**: pitch is preserved by Preprocessing V1, so the −7°…+29° setup-dependent camera tilt will appear as
   body lean (bow-like). Options for later: per-setup/per-sequence gravity estimate and correction, pitch augmentation,
   or accepting it — the webcam has its own unknown tilt.
9. **Window length** vs the 20 % of sequences under 60 frames (§6.8).
10. **Splits**: use the standard cross-subject / cross-view protocols (not random), never mixing a sequence's windows.

Action names are not stored in the files. For reference only (NTU paper, not verified from the data): A001–A049 are
single-person daily/health actions (e.g. A023 hand waving, A024 kicking something, A031 pointing, A038 salute), and
A050–A060 are two-person interactions.
