# NTU RGB+D 60 adapter — V1 (NTU `.skeleton` → CanonicalBody V1)

Scope: turn one NTU RGB+D 60 recording into CanonicalBodyFrames of ONE selected performer, faithfully.
It ends at CanonicalBody: no resampling, windows, standardization, splits, action subsets or training.
Code: `research/body-actions/ntu/`. Tests: `research/body-actions/ntu/ntu*.test.ts`. Source investigation: `research/body-actions/docs/ntu-investigation-report.md`.
CanonicalBody V1 and Preprocessing V1 (`docs/perception/phase-1.5.md`) are unchanged.

```
.skeleton text ─► ntuParser.ts ─► NtuSequence / NtuFrame / NtuBody / NtuJoint      (what NTU stores)
                                   │
                                   ├─► ntuBodyTracks.ts + ntuBodySelection.ts ─► one performer bodyId | explicit non-selection
                                   ▼
                  ntuAdapter.ts ─► NtuAdaptedSequence { frames: NtuAdaptedFrame { body: CanonicalBodyFrame | null } }
                                   ▼
                  ntuCanonicalBodyFrames() ─► CanonicalBodyFrame[] ─► Preprocessing V1 (unchanged)
```
Boundaries (architecture-tested): the parser imports only the joint spec and raw types; nothing outside
`research/body-actions/ntu/` imports NTU code; temporal/preprocessing code never mentions NTU; the adapter uses no Node APIs.
(`canonicalBodySpec.ts` has always carried a documentation-only NTU source table; the adapter's mapping is tested
against it.)

## 1. Source dataset
NTU RGB+D 60, 3D skeletons (`nturgb+d_skeletons/`, 56,880 files, 17 setups × 3 cameras × 40 performers × 2
replications × 60 actions). Kinect v2, camera space, meters. No timestamps (nominal 30 Hz). Research dataset
with access conditions: only minimal excerpts are committed (`research/body-actions/fixtures/ntu-excerpts/`, 6 recordings, 5–10 frames each).

## 2. Filename metadata
`^S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})(\.skeleton)?$` → `{ name (stem), setup, camera, performer,
replication, action }`. The stem is the canonical `sequenceId`. The parser attaches metadata but applies no
dataset policy (no action/subject filtering anywhere in this adapter).

## 3. Parser (`ntuParser.ts`)
Strict: every count read, every body/joint record traversed, exact token counts (10 per body line, 12 per joint
line), exactly 25 joints per body, tracking states ∈ {0,1,2}, numbers matched against a strict grammar (the only
non-finite token accepted is the literal `NaN` NTU stores in 2D projection fields), CRLF or LF, only blank lines
after the last frame. Failures throw `NtuParseError(kind, line)`: `badFileName | truncated | badCount |
badTokenCount | badNumber | badJointCount | badTrackingState | trailingContent`. Nothing is defaulted or fabricated;
a frame with no bodies is an empty list. **Body ids are strings**: Kinect ids are 64-bit and 3,951 of the 5,426
distinct NTU ids would collide as JS numbers. All 2D/orientation/hand fields are kept for diagnostics only.
One file at a time, pure function of its text → bounded memory.

## 4. Source joint order (`ntuJoints.ts`, authoritative)
Kinect v2 `JointType`, 0-based (NTU docs are 1-based = index + 1):
`0 SpineBase 1 SpineMid 2 Neck 3 Head 4 ShoulderLeft 5 ElbowLeft 6 WristLeft 7 HandLeft 8 ShoulderRight
9 ElbowRight 10 WristRight 11 HandRight 12 HipLeft 13 KneeLeft 14 AnkleLeft 15 FootLeft 16 HipRight 17 KneeRight
18 AnkleRight 19 FootRight 20 SpineShoulder 21 HandTipLeft 22 ThumbLeft 23 HandTipRight 24 ThumbRight`.
Left/Right are the performer's **anatomical** sides (verified: right-labelled hands/feet dominate one-hand/foot
actions; REPORT §6.3). Named constants only (`NTU_JOINT.WristLeft`), no magic indices.

## 5. Coordinate conversion (`ntuToCanonicalPosition`, the only sign flips)
Kinect camera space: +X sensor's left (= performer's right when facing the sensor), +Y up, +Z away from the sensor.
Canonical: +X performer's anatomical left, +Y up, +Z toward the camera.

**canonical = (−x, y, −z)** — a proper rotation (180° about +Y, det +1), meters preserved, no scaling.
Implemented as `0 − v` (no −0). **Origin = the camera**: joint positions stay camera-relative (a performer 3 m
away has z ≈ −3) and `translation = (0,0,0)`, valid, confidence 1 — the origin is known exactly (types.ts: "NTU: the
camera"). **No camera-tilt correction** (see §11).

## 6. 25 → 15 mapping (`NTU_TO_CANONICAL`)
| canonical | NTU source |
|---|---|
| pelvis | midpoint(HipLeft, HipRight) — **not** SpineBase |
| shoulderCenter | midpoint(ShoulderLeft, ShoulderRight) — **not** SpineShoulder / Neck |
| head | Head |
| left/right Shoulder, Elbow | ShoulderLeft/Right, ElbowLeft/Right |
| left/right Wrist | **WristLeft/Right** (never Hand, HandTip or Thumb) |
| left/right Hip, Knee, Ankle | HipLeft/Right, KneeLeft/Right, AnkleLeft/Right |

13 of 25 Kinect joints are read. The derived joints use exactly the runtime adapter's definition (hip / shoulder
midpoints; valid iff both sources valid; confidence = min), as required by `canonicalBodySpec.ts`.
**Unavoidable semantic mismatches** (unchanged from phase-1.5 §13): Kinect Head (head centre) vs runtime ear
midpoint; Kinect vs MediaPipe shoulder/hip placement (Kinect hips are closer together: pelvis→hip 0.075 m); monocular
MediaPipe depth vs real Kinect depth.

## 7. Tracking-state and position policy (`interpretNtuJoint`)
| source joint | canonical point |
|---|---|
| Tracked (2), usable position | valid, confidence **1.0** |
| Inferred (1), usable position | valid, confidence **0.75** |
| NotTracked (0) | invalid, confidence 0, position (0,0,0) |
| any state, position not usable | invalid, confidence 0, position (0,0,0) |

*Usable position* = finite ∧ z > 0 (in front of the sensor). This rejects NTU's exact (0,0,0) placeholder: z = 0
is the sensor itself, and no other joint in the dataset has z ≤ 0. Of the 5,775 (0,0,0) joints, all but 8 are
NotTracked (the 8 carry another state but are still physically impossible). A joint with x = 0 or y = 0 alone is
legitimate and kept.

**Why these confidences.** Preprocessing V1 reads only `valid` (resampler: `valid` decides brackets; confidence is
merely interpolated as metadata; normalization and masks use `valid` only). So any confidence changes nothing
downstream — tested: tensors are bit-identical if Inferred confidence is replaced by 1. The values keep Tracked vs
Inferred distinguishable in metadata, and 0.75 is strictly above `RUNTIME_BODY_MIN_VISIBILITY` (0.5, inclusive)
so a consumer that re-applied the runtime reliability rule would still agree with `valid = true`. Confidence is
never a model input.

**Why Inferred is valid.** Inferred covers ~37 % of wrists and ~20 % of shoulders (validation §T); dropping it would
erase a third of all arm data. Inferred positions are usable but noisier (forearm length deviation p50/p90 2/6 cm vs
1/4 cm tracked — REPORT §6.5). Treating Inferred as invalid remains a possible later experiment; the canonical
schema would not change.

Missing joints are never filled spatially; a derived joint with one invalid source is invalid.

## 8. Body-level invalidity
A body record with trackingState 0 (1,181 records; they contain (0,0,0) joints) never yields a canonical body:
`canonicalBodyFromNtuBody` returns `{ ok: false, reason: "bodyNotTracked" }` and the frame is missing.

## 9. Performer selection (`ntuBodySelection.ts`) — sequence level, action-agnostic
1. **Tracks** = body records grouped by Kinect bodyId. Features over the track's tracked records (medians):
   height (y-extent of observed joints), width (x-extent), aspect = width/height, torso, shoulder width, depth,
   tracked-joint fraction, uprightness, motion (diagnostic only).
2. **Plausible candidate** ⇔ ≥ 5 tracked records ∧ height ≥ 0.40 m ∧ aspect ≤ 1.5.
3. 0 candidates → `noPlausibleBody`; 1 → **selected** (`onlyCandidate`).
4. ≥ 2 candidates never overlapping in time → `ambiguous: sequentialIdentities` (identities are not stitched in V1).
5. ≥ 2 overlapping candidates → selected (`onlyPersonLike`) only if exactly one is **person-like** (height ≥ 0.70 m
   ∧ aspect ≤ 0.90); otherwise `ambiguous: multiplePersonLikeBodies | noPersonLikeBody`. No forced choice.

**Evidence** (production features of every track, `research/body-actions/ntu/dump-track-features.ts`): lone performers in
A001–A049 (44,365 tracks) have height p0.1/p1/p50 = 0.55 / 0.72 / 1.30 m and aspect p50/p99/p99.9 = 0.34 / 0.89 / 1.33.
Extra tracks in single-person recordings have median height 0.55 m and aspect 0.90 (Kinect ghosts: short, wide,
often farther away, persisting through the whole recording). Loose bounds sit beyond the lone-performer p0.1/p99.9,
so they reject only 21 of 44,365 lone performers (0.05 %, mostly bent/fallen people — those recordings become
`noPlausibleBody`, i.e. excluded rather than mislabelled); the person-like profile ≈ lone-performer p1/p99 is only a
tie-breaker. In multi-track single-person recordings, the selected track is also the tallest in 97 % of cases.
**Not used:** amount of motion (ghosts jitter: "most motion" picks the ghost), track length alone (ghosts persist),
action labels. Tests prove the decision does not depend on the action code.

**Continuity.** The selection is one bodyId for the whole recording. Frames where it is absent are missing
(`selectedBodyAbsent`); it is never replaced by another body in some frames, and a temporarily better-looking
candidate cannot take over.

## 10. Adapter output (`ntuAdapter.ts`)
`adaptNtuSequence(seq) → NtuAdaptedSequence { meta, sequenceId, status, selection, frames }`; `frames` has ONE
entry per SOURCE frame (original `frameIndex`) when a performer is selected, and is empty otherwise.
`NtuAdaptedFrame { frameIndex, timestampMs, sourceBodyId, body: CanonicalBodyFrame | null, rejectionReason:
noBody | selectedBodyAbsent | bodyNotTracked | null, diagnostics { bodiesInFrame, jointCounts } }`.
CanonicalBodyFrames contain no NTU fields (`rejectedReason` is the existing metadata slot).

**Missing frames** stay missing: `body = null` — no copying, interpolation, zero-filled "valid" skeletons.
`ntuCanonicalBodyFrames()` gives the list Preprocessing V1 consumes: missing frames become explicit all-invalid
frames (exactly like the runtime adapter's "noBody"), which keeps the sequence anchor at frame 0.
**Timestamps** `frameIndex · 1000 / 30` ms coincide bit-exactly with the canonical 30 Hz grid (`gridTimeMs(0, k)`),
so resampling reproduces source frames exactly. Note: gap bridging (≤ 150 ms) is Preprocessing V1's resampler, a
later stage — a one-frame NotTracked gap is bridged there, not by the adapter (tested).

## 11. Known limitations
- **Camera tilt is not corrected.** Axes are camera-aligned; setup-dependent camera pitch (median spine tilt −7° … +29°
  per setup, REPORT §6.3) appears as body lean, which Preprocessing V1 preserves. Future experiment: per-setup gravity
  estimate / pitch augmentation. The adapter never rotates skeletons.
- **Collapsed shoulders in side views (Preprocessing V1 interaction).** Kinect often places both shoulders almost
  together in the ~90° PROFILE views (C002/R001, C003/R002 — the paper's side views; shoulder-based yaw under-reads
  them as ~50–60° precisely because the shoulders collapse). Only 85.8 % / 86.3 % of those frames give a
  Preprocessing V1 scale sample (3D width ∈ [0.15, 0.70] m) vs ≥ 99.5 % in other views; 4.1 % of selected A001–A049
  recordings are unusable as a single whole-sequence window. Also 2.5 % of side-view frames have the shoulder order
  flipped (0.07–0.3 % frontal). Faithful to the source; to be handled when choosing windows/data (not here).
- **Within-track Kinect glitches.** 1,744 frame-to-frame shoulderCenter steps > 0.5 m in 729 selected A001–A049
  recordings, inside ONE Kinect track (also in single-track files) — skeleton re-fits while bending (shoe on/off,
  nausea, falling). Not identity switches; kept as observed.
- Ambiguous / sequential-identity recordings are not resolved (reported instead). Two-person interactions are not
  modelled.

## 12. Multi-person recordings (A050–A060)
Parsed exactly like everything else. The single-performer API reports them as `ambiguous` (9,912 of 10,428 have two
person-like bodies); 498 recordings where only one person was tracked are technically "selected". Excluding
interactions belongs to the later dataset-selection layer — nothing here knows about action codes.

## 13. What this adapter deliberately does NOT do
Resample, interpolate, pad, window, choose T, standardize, split, choose actions, correct tilt, stitch identities,
model interactions, filter glitches, use confidence as a feature, or change CanonicalBody / Preprocessing V1.

## 14. Tooling (dev only, read-only on the dataset)
`node research/shared/run-ts.mjs <entry.ts> …` bundles a TS entry (rolldown, already installed with Vite) and runs it
with worker threads (`research/body-actions/ntu/datasetPool.ts`, one file per worker at a time):
- `research/body-actions/ntu/validate-adapter.ts` — dataset-wide validation → `tmp/ntu_investigation/adapter_validation.json`,
  `adapter_unresolved_A001-A049.txt` (~32 s for 56,880 files)
- `research/body-actions/ntu/dump-track-features.ts` — selection evidence → `tmp/ntu_investigation/tracks.csv.gz`
- `research/body-actions/ntu/export-canonical-samples.ts` + `plot_canonical_samples.py` — visual check → `tmp/ntu_investigation/visual/`
- `research/body-actions/ntu/make_test_excerpts.py` — regenerates `research/body-actions/fixtures/ntu-excerpts/`
