# Body Actions V1 — frozen dataset contract

**Status: frozen (1.0.0, 2026-09-29).** Manifests: `research/body-actions/manifests/`. Window policy (reference
implementation): `research/body-actions/training/window_policy.py`. Design analysis: `research/body-actions/docs/body-actions-v1-design.md`.
Nothing here changes CanonicalBody V1, Preprocessing V1 (PREPROCESSING_VERSION 1) or NTUAdapter V1.

## 1. Classes (index = rank of the NTU action id)
| index | NTU | action | | index | NTU | action |
|---|---|---|---|---|---|---|
| 0 | A006 | pick up | | 9 | A027 | jump up |
| 1 | A007 | throw | | 10 | A031 | point to something |
| 2 | A008 | sit down | | 11 | A035 | nod head / bow |
| 3 | A009 | stand up | | 12 | A038 | salute |
| 4 | A010 | clapping | | 13 | A039 | put palms together |
| 5 | A022 | cheer up | | 14 | A040 | cross hands in front |
| 6 | A023 | hand waving | | 15 | A042 | staggering |
| 7 | A024 | kicking something | | 16 | A043 | falling down |
| 8 | A026 | hopping | | | | |

Postponed: A005 drop (object-dependent), A034 rub two hands (fine hand motion → future hand model),
A036 shake head (head rotation not representable by one head point). The network only sees indices 0..16.

## 2. Temporal representation
Source 30 Hz (NTU frame index · 1000/30 ms) → **T = 30 timesteps at source stride 2 = 15 Hz, 2 s of history**
(59-frame span) → Preprocessing V1 window tensors → frame features [T = 30, F = 64] with root. No
complete-sequence resampling, no duration feature. Identical representation for MLP and LSTM and for the live
sliding webcam buffer (`WindowSpec { length: 30, stride: 2 }`).

A window is a **plan** of 30 entries (oldest first): a source-frame index of the recording, or missing. Plans only
select real frames; missing timesteps are Preprocessing V1 missing data (zeros, mask 0). No pose is ever
repeated, interpolated beyond the source, or invented. (Frames the adapter marked missing stay missing too.)

## 3. Evaluation windows (validation and test) — deterministic
Windows end at source frames `N−1, N−6, N−11, …` while the whole 59-frame span lies inside the recording. A
recording shorter than 59 frames gets **one** window ending at its last frame, earlier steps missing.
Justification: a live window always ends "now", so the end-aligned rule is the live-compatible one, and it needs
no randomness. Metrics: per window, and per recording = mean of its window logits. Same recording → same windows →
same result on every run.

## 4. Training windows — missingness made non-predictive
Purpose: **not** to simulate NTU clip boundaries, but to make the amount and position of missing timesteps carry no
class information, so the model cannot learn "number of missing steps = action". (Live, after a 2 s warm-up, the
buffer is normally full; missing steps come from tracking loss, not from the action.) Per draw:
1. pick a train recording uniformly (**the recording, not its number of windows, is the sampling unit**);
2. draw a visible length V ~ Uniform{15 … 30}, **independent of the class** (15 = the least a window can have and
   still pass Preprocessing V1's 50 % shoulder-scale rule);
3. if that recording cannot show V real steps (short clip), re-assign the draw to a uniformly chosen recording of
   the **same class** that can — class frequencies unchanged, V stays class-independent;
4. random stride phase, random crop of V consecutive steps inside the recording, random placement of the block
   inside the 30 steps; all other steps missing;
5. redraw if the plan fails Preprocessing V1 usability (< 15 scale steps).
No window materialization: a draw is (recording, plan). Deterministic under a fixed `random.Random(seed)`.

## 5. Acceptance: padding-only baseline (validation subjects; test untouched)
Classifier on missingness only (leading / trailing / internal missing steps; no coordinates), fit on train
subjects, scored on validation subjects (`research/body-actions/dataset/padding_baseline.py`):
| policy | accuracy |
|---|---|
| chance (1/17) | 5.88 % |
| previous: one end-aligned window per recording | 10.06 % |
| previous: all deterministic windows | 18.67 % |
| random placement only | 9.97 % |
| random length capped by the recording | 6.78 % |
| **frozen training policy** (train draws → validation draws) | **5.91 %** |
| frozen training policy → deterministic validation windows | 2.29 % (no usable mapping learned) |

## 6. Sampling behaviour (train split, 433,350 simulated draws, seed 20260929)
- class share of draws 5.71–6.02 % (uniform = 5.88 %); no class weighting needed (train recordings 493–529 per class,
  max/min 1.073).
- relative recording weight p5/p50/p95 = 0.44 / 1.02 / 1.50 (short recordings ≈ 0.8×, full-span ≈ 1.1× — the cost
  of class-independent missingness). Per-window sampling would give 0.34 / 0.68 / 3.06 (max 9.5×) and class shares
  2.3–19.7 %.
- visible steps ≈ uniform over 15…30 (5.9–6.4 % each).

## 7. Subjects (NTU RGB+D 60 cross-subject; validation carved from the official training subjects)
- train: 1, 5, 8, 14, 15, 16, 17, 18, 25, 27, 28, 31, 34, 35, 38
- validation: 2, 4, 9, 13, 19
- test (official NTU test group, untouched): 3, 6, 7, 10, 11, 12, 20, 21, 22, 23, 24, 26, 29, 30, 32, 33, 36, 37, 39, 40
Pairwise disjoint, union = 1..40 (verified by the freeze script and `research/body-actions/manifests.test.ts`).

## 8. Kept policies
Preprocessing V1 unchanged (no torso-scale fallback, no tilt correction) · profile recordings kept when a V1 window
exists; view per class in `statistics.json` · Kinect > 0.5 m jumps kept; counts in `statistics.json` · NTUAdapter V1
tracking semantics (Tracked 1.0 / Inferred 0.75 valid; NotTracked / impossible invalid).

## 9. Exclusions (`excluded.json`, one reason per recording, checked in this order)
| reason | count |
|---|---|
| emptyRecording | 36 |
| noPlausiblePerformer | 8 |
| ambiguousPerformer:multiplePersonLikeBodies / noPersonLikeBody / sequentialIdentities | 125 / 6 / 2 |
| insufficientObservedFrames (< 50 % observed) | 9 |
| noValidPreprocessingWindow:tooShort (< 29 frames) | 3 |
| noValidPreprocessingWindow:insufficientScaleSamples (no usable deterministic window; profile views) | 600 |
| **total** | **789** of 16,116 |
Per action: A006 21 · A007 42 · A008 31 · A009 54 · A010 55 · A022 55 · A023 46 · A024 51 · A026 49 · A027 55 ·
A031 78 · A035 41 · A038 44 · A039 44 · A040 42 · A042 24 · A043 57.

## 10. Counts (recordings)
Total 16,116 → included 15,327 (train 8,667 · validation 2,166 · test 4,494), excluded 789.
| idx | NTU | train | val | test | | idx | NTU | train | val | test |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | A006 | 529 | 128 | 270 | | 9 | A027 | 493 | 131 | 269 |
| 1 | A007 | 517 | 121 | 268 | | 10 | A031 | 493 | 123 | 254 |
| 2 | A008 | 523 | 128 | 266 | | 11 | A035 | 512 | 128 | 267 |
| 3 | A009 | 505 | 127 | 262 | | 12 | A038 | 512 | 127 | 265 |
| 4 | A010 | 511 | 123 | 259 | | 13 | A039 | 511 | 129 | 264 |
| 5 | A022 | 506 | 124 | 263 | | 14 | A040 | 511 | 130 | 265 |
| 6 | A023 | 508 | 129 | 265 | | 15 | A042 | 526 | 131 | 267 |
| 7 | A024 | 502 | 129 | 266 | | 16 | A043 | 504 | 129 | 258 |
| 8 | A026 | 504 | 129 | 266 | | | | | | |

## 11. Reproduce / verify
`node research/shared/run-ts.mjs research/body-actions/dataset/export-frame-flags.ts` (frame flags via the production adapter +
Preprocessing V1) → `python3 research/body-actions/dataset/freeze_manifests.py` (writes and verifies: no duplicates, no
cross-split recording, no subject leakage, files exist locally, 17 actions only, selected performer, ≥ 1 usable
window, Python usability == TS Preprocessing V1 on every evaluation window, reasons for all exclusions, labels
0..16, seeded reproducibility, byte-identical rebuild). Policy tests: `python3 -m unittest discover -s research/body-actions/training`.
