# Body Actions V1 — dataset design (NTU RGB+D 60) — **PROPOSAL, not frozen**

> **Superseded for final decisions by `research/body-actions/docs/body-actions-v1.md` (frozen 2026-09-29).** This document is the analysis
> behind it. The proposal's §F/§U short-clip padding (end-aligned, leaks class at 10.1 %) was replaced by the class-independent
> training policy; `data/ntu/body-actions-v1-proposal/` was replaced by `research/body-actions/manifests/`.

Design only: nothing trained, the notebook, CanonicalBody V1, Preprocessing V1 and NTUAdapter V1 are unchanged.
Every number below comes from the full NTU RGB+D 60 set processed by the production adapter + unchanged Preprocessing V1.
Reproduce (≈ 1 min): `node research/shared/run-ts.mjs research/body-actions/dataset/analyze-candidates.ts` →
`python3 research/body-actions/dataset/summarize_candidates.py` · `export-features.ts` → `propose_split.py` ·
`plot_resampling_examples.py` · `build_manifests.py` (provisional manifests: `data/ntu/body-actions-v1-proposal/`).
Design decisions used **validation subjects only**; official test subjects were never looked at for choices.

Views (NTU paper §3.1, verified): cameras at −45°/0°/+45°, the performer faces the left or right camera →
C001 = 45° views; C002R002 / C003R001 = **front**; C002R001 / C003R002 = **~90° profile**.

## A. Candidate-action quality (all 948 recordings per action)
"V1 fail" = the whole selected sequence as one Preprocessing V1 window is unusable (only reason seen:
`insufficientScaleSamples`). NC = non-neural nearest-class-centroid accuracy, train subjects → validation subjects
(§D). Every action: 40 subjects, 3 cameras, 2 replications; canonical joint validity ≥ 99.995 %.

| A | action | sel/948 | empty·noPlaus·ambig | frames min/p10/med/p90/max | missing % | Inferred % of joints (frames with any) | V1 fail % (front/45°/profile) | NC % |
|---|---|---|---|---|---|---|---|---|
| A005 | drop | 935 | 5·1·7 | 34/50/59/74/100 | 0.01 | 12.8 (59) | 6.0 (0/0.6/17.6) | 22 |
| A006 | pick up | 938 | 4·0·6 | 54/65/81/100/131 | 0.05 | 21.8 (75) | 3.4 (0/0.3/10.1) | 62 |
| A007 | throw | 942 | 1·0·5 | 37/50/62/80/136 | 0.27 | 13.2 (64) | 4.4 (0/0/13.1) | 50 |
| A008 | sit down | 937 | 3·1·7 | 46/56/74/91/119 | 0.36 | 18.4 (74) | 3.3 (0/0/10.0) | 82 |
| A009 | stand up | 933 | 10·0·5 | 39/50/63/78/120 | 0.05 | 15.6 (71) | 4.4 (0/0/13.6) | 91 |
| A010 | clapping | 935 | 6·0·7 | 38/54/69/87/140 | 0.16 | 15.1 (77) | 4.5 (0/0/13.7) | 5 |
| A022 | cheer up | 937 | 5·0·6 | 44/54/69/87/160 | 0.00 | 13.0 (57) | 4.5 (0.3/0/13.3) | 70 |
| A023 | hand waving | 937 | 4·0·7 | 41/54/69/89/202 | 0.00 | 13.0 (61) | 3.7 (0.3/0/11.0) | 28 |
| A024 | kicking something | 940 | 1·1·6 | 40/50/64/79/106 | 0.17 | 14.2 (66) | 4.9 (0/0/14.7) | 57 |
| A026 | hopping | 940 | 0·1·7 | 53/69/84/103/143 | 0.06 | 14.2 (68) | 5.2 (0.3/0/15.4) | 38 |
| A027 | jump up | 942 | 0·1·5 | 37/49/62/75/106 | 0.00 | 14.6 (63) | 5.0 (0/0/15.1) | 40 |
| A031 | point to something | 938 | 1·0·9 | 29/43/54/71/110 | 0.01 | 14.1 (68) | 6.0 (0.3/0.3/17.4) | 12 |
| A034 | rub two hands | 938 | 0·0·10 | 43/54/70/94/175 | 0.00 | 15.2 (77) | 4.9 (0/0/14.8) | 12 |
| A035 | nod head/bow | 937 | 0·1·10 | 39/56/70/86/188 | 0.05 | 24.5 (77) | 4.1 (0.3/0/11.9) | 80 |
| A036 | shake head | 938 | 1·0·9 | 40/57/71/93/165 | 0.00 | 14.7 (63) | 5.9 (0/0/17.7) | 24 |
| A038 | salute | 938 | 0·0·10 | 34/44/56/72/104 | 0.00 | 13.6 (59) | 3.7 (0/0/11.3) | 57 |
| A039 | put palms together | 939 | 0·0·9 | 32/43/55/73/97 | 0.05 | 14.9 (76) | 3.2 (0/0/9.6) | 61 |
| A040 | cross hands in front | 937 | 0·0·11 | 26/38/49/63/102 | 0.00 | 14.1 (72) | 2.3 (0/0/7.1) | 66 |
| A042 | staggering | 939 | 0·0·9 | 66/81/102/130/198 | 0.19 | 14.9 (67) | 2.3 (0/0/7.1) | 21 |
| A043 | falling down | 930 | 1·3·14 | 40/49/62/80/139 | 0.12 | 26.0 (79) | 4.1 (0/0/12.3) | 88 |

**Data quality is good and uniform for all 20.** No action has a data-quality problem: ≥ 930/948 selected, missing
frames ≤ 0.4 %, V1 failures are a profile-view artefact shared by every action (§J). Differences between actions are
classification-difficulty or representation questions, not data quality.

## B / C. Recommendation (17 actions in V1, 3 postponed)
**V1 (17):** A006 pick up, A007 throw, A008 sit down, A009 stand up, A010 clapping, A022 cheer up, A023 hand waving,
A024 kicking something, A026 hopping, A027 jump up, A031 point to something, A035 nod head/bow, A038 salute,
A039 put palms together, A040 cross hands in front, A042 staggering, A043 falling down.

**Postpone (representation, not difficulty):**
| A | reason |
|---|---|
| A005 drop | defined by an object leaving the hand; the body motion (arm lowers, hand opens) is small and generic; no object information in CanonicalBody. |
| A034 rub two hands | defined by palm/finger rubbing; the wrists barely move (torso spread 0.039, the lowest-motion class); belongs to the future CanonicalHand model. NC 12 %. |
| A036 shake head | head rotation about the neck is not captured by a single head point (documented limitation, phase-1.5 §2); NC 24 %. |

Kept although hard (these are classification problems the models should face): A010 clapping (NC 5 % because a
centroid averages out the oscillation; the wrist distance oscillates — a temporal cue), A031 point, A042 staggering,
A023 waving. A035 "nod head/bow" is kept but its label mixes a head-only variant (weakly represented) with a torso bow
(well represented) — expect some label noise.

## D. Confusing pairs (validation, non-neural nearest centroid; both directions)
A034–A039 75 · A010–A039 70 · A031–A038 62 · A023–A038 60 · A027–A036 43 · A005–A027 39 · A006–A035 37 ·
A023–A031 36 · A039–A040 34 · A010–A023 32 · A007–A031 31 · A024–A026 30.
Expected, deliberately kept, pairs that test temporal modelling:
- **sit down ↔ stand up** — same poses in reverse order (NC 82 / 91 %: order is recoverable from complete trajectories; a
  2 s window covers most of both, median 74 / 63 frames);
- **hopping ↔ jump up** — one-legged repeated vs two-legged single jump; ankles and root differ; different tempo;
- **hand waving ↔ salute ↔ point** — raised arm; differ by wrist position (forehead vs above head vs forward) and
  oscillation;
- **clapping ↔ put palms together ↔ cross hands** — hands meet in front of the chest; differ by oscillation (clap), static
  contact (palms) and crossing (left wrist right of the right wrist);
- **nod/bow ↔ pick up** — torso pitch; pick up goes much lower (hands to the floor);
- **kicking ↔ hopping**, **staggering ↔ falling** — leg dynamics; falling ends low.
Faces, fingers and objects are absent from CanonicalBody; no remaining V1 action is *defined* by them.

## E. Sequence lengths (selected candidates, 30 Hz)
Overall p10/median/p90 = 49/66/92 frames (table §A per action). Shortest: A040 cross hands (median 49), A031, A039, A038
(54–56). Longest: A042 staggering (102), A026 hopping (84), A006 pick up (81). Clips are annotator-trimmed and
typically start with ≈ 0.5 s of idle (§4 figure).

## F. Temporal strategies
Window fit on real data (all 18,750 selected candidates):

| strategy | no padding needed | usable (V1) | coverage of the action (median) |
|---|---|---|---|
| A. fixed 60 frames @30 Hz (2 s), crop/slide | 67.2 % | 95.4 % (centre) / 96.5 % sliding | 0.91 |
| D. T=30 @15 Hz (stride 2, same 2 s) | 69.9 % | 95.6 % / 96.5 % | 0.89 |
| D'. T=30 @30 Hz (1 s) | 100 % | 95.8 % | 0.45 |
| T=45 @15 Hz (3 s) | 12.0 % | 89.4 % | 1.00 |
| C. complete sequence → T (30 or 60) | n/a | 95.8 % / 95.7 % | 1.00 (time-normalized) |

- **A/D fixed-duration windows** — keep real tempo and duration (a jump looks like a jump of that speed); the same
  `WindowSpec` the live `CanonicalObservationBuffer` produces → identical train/inference representation; MLP and LSTM
  get the same [T, F]. Lose: the part of long actions outside the window (median action coverage 0.89); short actions
  need padding (30 %).
- **B padding** — how short clips enter A/D; honest (masked = missing, no fabricated pose). Risk: padding amount
  correlates with class (A040 79 % padded vs A042 0 %); a padding-only classifier reaches 10.1 % vs 5.9 % chance on
  validation subjects — a weak shortcut, and live windows are never padded (§U).
- **C complete-sequence resampling** — preserves start/middle/end and ordering of the whole clip; erases duration and
  speed (the same physical jump is stretched 2.5× if the clip is 43 vs 106 frames — §4 figure); needs the action's start
  and end, which a live webcam stream does not have → a train/inference mismatch unless a segmenter is added.
- **E variable length + packing** — LSTM only; the MLP cannot consume it → breaks the MLP/LSTM comparison; live inference
  would still use fixed windows.

## G / H. Recommended: fixed-duration windows, **T = 30 at stride 2 (15 Hz), 2 s nominal (59-frame span)**
Same 2 s duration and coverage as T=60@30 Hz (strategy A) at half the input size (30×64 = 1,920 MLP inputs instead of
3,840) and a model rate below every runtime rate (webcam ≈ 18–30 Hz; the resampler bridges the rest). Nothing
relevant is lost at 15 Hz: wrist/ankle motion energy above the 7.5 Hz Nyquist is 2 % (median; RMS ≈ 13 mm = Kinect
jitter), p99 18 % (noise-dominated, e.g. still wrists during head shakes). 2 s covers ≥ 89 % of the median action while
keeping recognition latency reasonable; 3 s would pad 88 % of recordings.
- **Longer than 59 frames:** sliding windows every 5 source frames (training); evaluation reports window-level metrics
  and recording-level (mean of window logits).
- **Shorter:** one window; the real frames are **END-aligned** (like a live window that ends "now") and the leading
  timesteps are padding marked missing (mask 0). Never interpolated or duplicated.

## I. Duration: **omit in V1**
Duration alone predicts the class 13.5 % vs 5 % chance (20 actions) and mostly reflects annotator trimming, which does
not exist in a live stream. Fixed-duration windows already carry real tempo. Not stored as a model input.

## J. Shoulder-scale failure (Preprocessing V1 unchanged)
- Failures (`insufficientScaleSamples`) are **exclusively a profile-view phenomenon**: front 0.1 %, 45° 0.0–0.1 %,
  profile C2R1 13.4 % / C3R2 12.3 %. By setup 0.5 % (S02) … 10.3 % (S15); clustered by performer (P017 100, P016 89, P008 61
  failing profile recordings).
- In failing recordings the median shoulder width is 0.117 m (valid range 0.15–0.70) and only 19 % of frames (p50) give a
  scale sample: Kinect places both shoulders almost together when it sees the performer side-on.
- **Yaw is also degraded in profile views that PASS**: |V1 yaw| median 48° where the true view is ≈ 90°, and the hip line
  after the yaw rotation is off by 12° (p50) / 41° (p90), vs 2° / 7° in front views. The profile skeleton itself is poor.

## K. Scale fallback candidates (per-recording medians, camera-space meters)
| measurement | front p10/50/90 | profile p10/50/90 | profile ÷ front, same subject & setup (p10/50/90) | in V1 failures |
|---|---|---|---|---|
| shoulder width (V1) | 0.279/0.315/0.346 | 0.137/0.261/0.353 | 0.67/0.83/0.93 | 0.117 (collapsed) |
| hip width | 0.122/0.142/0.158 | 0.077/0.111/0.145 | 0.70/0.78/0.89 | 0.109 (collapses too) |
| torso (pelvis→shoulderCenter) | 0.406/0.466/0.505 | 0.376/0.456/0.521 | **0.92/0.97/1.05** | 0.461 (= usable 0.460), available 100 % |

- Torso length is view-invariant and always available; hip width collapses like the shoulders and changes with
  squatting (within-recording spread 0.48 for pick up).
- Torso vs shoulder scale (front, usable): ratio median 1.471, p10–p90 1.33–1.61, CV 0.097, correlation 0.54 → a torso
  fallback `scale = torso / 1.471` would differ from the shoulder scale by ≈ ±10 % between people.
- Torso is action-sensitive when bending: within-recording (p90−p10)/median 0.151 pick up, 0.139 bow, 0.122 fall, 0.111
  sit (vs 0.02–0.05 for arm actions); the window median absorbs part of it.
- Tolerant temporal sampling: lowering the 50 % rule to 25 % / 10 % would recover 364 / 480 of 804 failing recordings,
  but from the few frames whose shoulders happen to be separated — and yaw from those same frames.

## L. Recommended scale strategy: **keep Preprocessing V1; exclude the unusable windows (≈ 4 %, all profile)**
A fallback would recover mainly profile recordings whose **yaw normalization is unreliable anyway** (§J), with a scale
that differs ±10 % from the shoulder semantics and a constant (1.471) calibrated on Kinect proportions — MediaPipe's
torso/shoulder ratio is not known to match (different hip/shoulder definitions). The loss is 605 of 16,116 V1-action
recordings (3.8 %), present in every action (3.6 % of A006's … 20.6 % of A031's profile recordings), and profile views matter
least for a user facing a webcam. Usable profile recordings stay in V1 (view is recorded in `statistics.json` for later
ablation).

## M. Preprocessing V2? **Not now.** If later approved, the minimal change would be:
- current: scale = median shoulder width over samples in [0.15, 0.70] m; unusable if < 50 % of T; yaw from the same samples.
- proposed: if the shoulder rule fails, `scale = median(|shoulderCenter − pelvis|) / 1.471` over timesteps where both are
  valid (≥ 50 % of T), `yawEstimated = false` unless shoulder samples give a yaw; `reason = "torsoFallback"` metadata.
- files: `src/perception/preprocessing/bodyNormalization.ts`, `src/perception/constants.ts` (new constants), `src/perception/versions.ts`,
  `docs/perception/phase-1.5.md` §6, tests, and the TS/Python parity port.
- versioning: **PREPROCESSING_VERSION → 2**; model sidecars must declare it; `tests/fixtures/preprocessing-v1` stay valid for V1 and a new
  `tests/fixtures/preprocessing-v2/` would be generated — windows that currently fail the shoulder rule (e.g. fixtures with missing
  shoulders / upper-only bodies) change from all-zero to populated tensors; windows that pass are bit-identical.
- runtime: webcam users with occluded shoulders would start producing windows (behaviour change in the browser).

## N. Glitch jumps: **KEEP**
- 662 shoulderCenter jumps > 0.5 m (33 ms) in 320 selected candidate recordings (1.7 %); only 207 are isolated spikes that
  return within 3 frames. Concentrated in bending actions: A035 9.1 %, A006 6.5 %, A008 4.5 %, A043 3.4 %, A009 3.3 %;
  0–1 % elsewhere. Per joint: wrists/ankles most (≈ 900 each), hips/pelvis least (≈ 250).
- 15 m/s of the torso is not legitimate human motion: they are Kinect skeleton re-fits, inside one body track.
- Preprocessing V1 does not smooth: NTU frames sit on the grid, the resampler reproduces them exactly.
- In normalized tensors a jump frame's largest joint step (median 2.10 shoulder widths) is about the size of the top 1 %
  of ordinary steps (p99 1.90) — a large but not out-of-distribution step; the webcam tracker produces similar glitches.
- Filtering would modify source observations in ≈ 2 % of recordings for little gain → keep; per-recording counts are in
  `statistics.json` so a later ablation can test filtering.

## O. Official NTU RGB+D 60 cross-subject split (Shahroudy et al., CVPR 2016, §3.2.1 — read from the paper)
Training subjects: **1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38**; the remaining 20 are
test subjects: **3, 6, 7, 10, 11, 12, 20, 21, 22, 23, 24, 26, 29, 30, 32, 33, 36, 37, 39, 40** (40,320 / 16,560 samples).

## P. Validation subjects (carved from the official training subjects)
Deterministic exhaustive search over 3–6-subject subsets of the official training subjects: keep every setup in training;
choose the share of usable recordings closest to 20 %, then most setups covered, then fewest subjects, then
lexicographic (`research/body-actions/dataset/body_actions_lib.py`). Result: **validation = 2, 4, 9, 13, 19** (20.0 %,
16 of 17 setups). Train = **1, 5, 8, 14, 15, 16, 17, 18, 25, 27, 28, 31, 34, 35, 38**. Test = official test subjects.

## Q. Disjointness (checked programmatically in `check_disjoint` and on the written manifests)
train ∩ validation = ∅, train ∩ test = ∅, validation ∩ test = ∅; union = all 40 subjects; recording overlap between
`train.txt` / `validation.txt` / `test.txt` = 0; subjects parsed back from the manifests match the sets above.

## R. Per-class counts after exclusions (proposed 17 actions; recordings; train windows = sliding, hop 5)
| A | train | val | test | train windows | padded % |
|---|---|---|---|---|---|
| A006 | 529 | 128 | 270 | 2447 | 3 |
| A007 | 515 | 120 | 267 | 939 | 34 |
| A008 | 522 | 128 | 266 | 1819 | 12 |
| A009 | 505 | 127 | 262 | 967 | 35 |
| A010 | 511 | 123 | 259 | 1491 | 21 |
| A022 | 507 | 124 | 263 | 1450 | 19 |
| A023 | 508 | 129 | 265 | 1555 | 19 |
| A024 | 501 | 130 | 266 | 965 | 29 |
| A026 | 504 | 129 | 266 | 2909 | 1 |
| A027 | 493 | 131 | 269 | 895 | 34 |
| A031 | 493 | 124 | 255 | 731 | 63 |
| A035 | 509 | 128 | 267 | 1429 | 15 |
| A038 | 512 | 127 | 265 | 729 | 58 |
| A039 | 510 | 129 | 264 | 709 | 58 |
| A040 | 511 | 130 | 265 | 581 | 79 |
| A042 | 526 | 132 | 267 | 5026 | 0 |
| A043 | 504 | 129 | 258 | 844 | 35 |
| **total** | **8,660** | **2,168** | **4,494** | | |

Recordings are balanced (493–529 train per class). **Windows are not**: 581 (A040) … 5,026 (A042) — 8.7× — because long
actions yield more sliding windows. Not resampled here; a sampling/weighting policy is a training-phase decision (§U).

## S. Exclusion policy (machine-readable, `excluded.json`)
| reason | meaning | V1 actions |
|---|---|---|
| `emptyRecording` | no body in any frame | 36 |
| `noPlausibleBody` | only implausible bodies | 8 |
| `ambiguousPerformer:multiplePersonLikeBodies` / `:noPersonLikeBody` / `:sequentialIdentities` | adapter could not select one performer | 125 / 6 / 2 |
| `insufficientObservedFrames` | performer observed in < 50 % of frames | 9 |
| `tooShortForWindow` | too few real window steps for the 50 % scale rule | 3 |
| `preprocessingUnusable:insufficientScaleSamples` | no V1-usable window (shoulder collapse, profile) | 605 |
Nothing is dropped silently; order of checks as listed; parse errors would be `sourceCorruption` (none occur).

## T. Manifest / config format (`data/ntu/body-actions-v1-proposal/`, 452 KB)
`actions.json` (label ↔ NTU code ↔ name; postponed actions with reasons) · `train.txt` / `validation.txt` / `test.txt`
(one recording stem per line; file = `<ntuRoot>/<stem>.skeleton`, `ntuRoot` supplied at load time — no machine paths) ·
`excluded.json` (every excluded recording + reason + split) · `statistics.json` (per action × split: recordings,
windows, padded, views, glitch recordings; subject sets) · `dataset-config.json` (name/version/status, source,
contracts: body schema 1, preprocessing 1, adapter V1, 30 fps, timestamps; labels; subject split + protocol; quality,
tracking and temporal policies; features; generator; date) · `README.md` (PROVISIONAL banner).
Generated by `research/body-actions/dataset/build_manifests.py`; the raw NTU directory is never copied or modified.

## U. Unresolved decisions (why the manifests are provisional)
1. **Action set**: approve 17 (postpone A005 drop, A034 rub two hands, A036 shake head) — or keep some of them.
2. **Temporal spec**: approve T = 30 @ stride 2 (2 s) — the manifests' exclusions depend on it.
3. **Short-clip handling**: masked end-aligned padding (proposed, honest) carries a weak class shortcut (10.1 % vs
   5.9 %) and never occurs live. Options: accept; add random-offset / random-crop-length augmentation in training so
   padding occurs in every class; or pad with held edge poses (fabrication, rejected by default).
4. **Scale failures**: approve "exclude, no Preprocessing V2" (proposed) vs the torso fallback (§M).
5. **Window imbalance**: per-recording sampling weights or a cap on windows per recording (training phase).
Nothing else blocks freezing: split, exclusion reasons and manifest format are settled by this analysis.
