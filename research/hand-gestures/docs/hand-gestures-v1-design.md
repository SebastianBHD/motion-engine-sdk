# Hand Gestures V1 — design research

Status: **research / proposal, nothing frozen, nothing implemented.** Date: 2026-10-02.

Inputs: the full annotation audit ([`hagrid-v2-audit.md`](hagrid-v2-audit.md), JSON
[`hagrid-v2-audit-v2.json`](hagrid-v2-audit-v2.json)), the existing runtime code (`src/tracking`, `src/motion`,
`src/perception`), and primary sources listed at the end. Tags: **[Doc]** stated by an official source · **[Aud]** measured by
our audit · **[Code]** verified in this repository · **[Math]** derived below · **[I]** interpretation / proposal.

Hard constraints carried over: Body Actions V1 untouched; CanonicalHand (3D) untouched; MediaPipe indices never
become a model contract; training/runtime parity; MLP and LSTM must consume the same `[T, F]`; no pseudo-sequences
from independent images; T and sampling rate not chosen here.

---

## 1. Proposed class contract (17 classes)

Product decision: keep 1 background + 13 single-hand + 3 two-hand; defer `holy` and `hand_heart2`.
**1 + 13 + 3 = 17** ✔.

| id | name | kind | HaGRID source |
|---:|---|---|---|
| 0 | no_gesture | background | `no_gesture` boxes (dedicated file + secondary boxes in single-hand files) |
| 1 | like | single | `like` |
| 2 | dislike | single | `dislike` |
| 3 | fist | single | `fist` |
| 4 | palm | single | `palm` |
| 5 | peace | single | `peace` |
| 6 | ok | single | `ok` |
| 7 | point | single | `point` |
| 8 | middle_finger | single | `middle_finger` |
| 9 | rock | single | `rock` |
| 10 | call | single | `call` |
| 11 | one | single | `one` |
| 12 | four | single | `four` |
| 13 | grip | single | `grip` |
| 14 | hand_heart | two-hand | `hand_heart` only (never `hand_heart2`) |
| 15 | take_picture | two-hand | `take_picture` |
| 16 | timeout | two-hand | `timeout` |

[I] id 0 = background is deliberate (argmax-free rejection and thresholding stay simple). Every other HaGRID source
(holy, hand_heart2, stop, three, …) is **out of contract**: never relabelled, never silently merged into
no_gesture (see §3 for why they are not automatic negatives). No manifest is created by this document.

## 2. HaGRID evidence per class [Aud]

| class | train / val / test usable | train users | concern |
|---|---|---:|---|
| no_gesture | 129,569 / 16,479 / 24,884 | 14,805 | 98.5 % secondary "hanging hand" (§3) |
| like … grip (13) | 19.8k–29.0k / 2.75k–3.0k / 4.6k–5.0k each | 3,587 (call) – 8,010 (peace) | val has only ~420–480 users for most classes (call 1,241) |
| point | 26,851 / 2,754 / 4,574 | 5,200 | 3,400 empty landmark sets |
| grip | 26,678 / 2,880 / 4,757 | 4,572 | 2,054 empty landmark sets |
| middle_finger | 29,004 / 2,906 / 4,832 | 6,863 | 762 usable hands without user_id (excluded, §12) |
| hand_heart | 18,221 / 2,587 / 4,199 strict pairs | 3,047 | clean (84.6 % of records) |
| take_picture | 10,426 / 1,764 / 2,566 strict pairs | 1,927 | boxes overlap (IoU ≈ 0.24 median) |
| timeout | 4,422 / 607 / 1,148 strict pairs | 1,464 | 32 % no landmarks, 43 % one set; val only 233 pair users |

Single-hand classes: 69–81 % of usable hands are in single-box images; the rest share the image with one
`no_gesture` hand. Same-label double boxes ≤ 9 per class. Association to boxes: 96.0 % own box, 0.72 % swapped,
2.76 % ambiguous, 0.55 % none — the training adapter must associate geometrically and drop ambiguous sets.

## 3. no_gesture policy

**Facts.** [Doc] HaGRIDv2: one-handed gesture images carry one or two boxes; "the hanging hand is identified as the one
that is always below the hand with the gesture" and is labelled `no_gesture`. The v2 *dedicated* no_gesture class
"includes a broader range of natural hand positions (e.g., relaxed hands near the face, holding a cup, natural
gesticulation)". [Aud] Dedicated: 2,607 usable hands (829 / 141 / 383 users). Secondary: 168,325 usable hands from all
26 single-hand files, wrist median 8.9 palm scales from the gesture hand, 65 % with four extended fingers.

**[I] Interpretation.** Secondary negatives are, by the documented annotation rule, the *other, hanging hand*: many
users and scenes, one narrow pose family. Dedicated negatives are the diverse ones but are tiny.

**Proposal.**
1. Provenance is part of every no_gesture sample: `dedicated | secondary`, source file, split, user.
2. Never iterate all ~130k train negatives per epoch. Per epoch draw a no_gesture budget
   `B_ng = k × median(per-class positive count)` (k is an experiment parameter, start ≈ 1–2):
   - all dedicated samples every epoch (they are the only diverse negatives; optionally weighted);
   - secondary samples drawn **user-first** (uniform over users, then uniform within the user), stratified across
     the 26 source files, with a per-epoch deterministic seed (`seed = f(base_seed, epoch)`).
3. A frame-level sample built from a secondary hand shows **that hand alone** (the co-occurring gesture hand is masked,
   §8). This corresponds to a real runtime situation (only a relaxed hand visible) but is still a constructed view —
   reported separately in evaluation.
4. Out-of-contract HaGRID gestures (stop, three, two_up, …) are **not** used as negatives by default: several are
   near-duplicates of contract classes (stop ↔ palm, three ↔ four/peace variants, peace_inverted ↔ peace) and would
   inject label conflict. Using a curated subset as hard negatives is an explicit later decision.
5. Evaluation reports no_gesture metrics split by provenance (dedicated / secondary / later runtime).
6. **Runtime hard negatives** (collected later, not now) enter as a third provenance `runtime`, with their own
   recording sessions as the grouping unit: idle hands, transitions between gestures, unsupported poses, partially
   visible / truncated hands, hands entering and leaving, natural relaxed poses, near-miss poses of supported classes.

## 4. Official HaGRID documentation findings

| question | documented answer | our empirical finding |
|---|---|---|
| what produced `hand_landmarks` | [Doc] "auto-annotated with MediaPipe landmarks for each hand"; paper: "keypoints prepared by using the MediaPipe hand model" | [Aud] 21 × [x, y], same topology/order as MediaPipe; no z |
| MediaPipe version / representation | **not documented** | — |
| full image vs crops | **not documented** | [Aud] coordinates slightly outside [0, 1] (as MediaPipe produces on full frames); 0.72 % swapped / 2.76 % ambiguous box association suggests landmarks were produced independently of the YOLO boxes and then matched [I] |
| coordinate semantics | [Doc] MediaPipe: "x and y are normalized to [0.0, 1.0] by the image width and height respectively" | [Aud] consistent |
| bbox semantics | [Doc] "normalized COCO format [top left X, top left Y, width, height]"; boxes from a YOLOv10x "hand" detector trained on HaGRID | [Aud] consistent |
| united_bbox / united_label | [Doc] for two-handed gestures, "a box from the upper left edge of the left hand to the lower edge of the right hand"; null for one-handed | [Aud] equals the union of both boxes (< 1e-6) for every two-hand class except `xsign` |
| hand_heart vs hand_heart2 | [Doc] "'heart' (in two variations, see Fig. 1)"; no textual distinction | [Aud] geometrically different poses (§ audit 7) |
| no_gesture | [Doc] see §3 ("hanging hand"; broader natural positions in the dedicated class) | [Aud] dedicated 2.6k vs secondary 168k usable |
| split | [Doc] "76% / 9% / 15% by subject user_id"; 57,656 / 4,209 / 4,114 subjects; "hashed user IDs … to split the dataset on their own" | [Aud] 57,655 real train ids **+ the empty id** = 57,656 → the official count treats the 7,136 empty ids as one subject; 2 ids cross train/test |
| user_id format | hashed; 32- vs 64-hex lengths **not documented** | [Aud] 50 % / 49 %; no relation to aspect mode |
| image size / orientation | [Doc] "primarily Full HD RGB images" (1920 × 1080); HaGRID v1: devices were "smartphones, personal computers, and tablets"; orientation **not documented** | [Aud] two per-user anisotropy modes (§10) — consistent with mixed devices/orientations, unverifiable per image |
| temporal / dynamic | [Doc] each image is a photo ("take a photo of themselves with the particular gesture"); the dynamic algorithm "processes each frame independently … queue of the recognized crops over the last n frames, n = 30", trained on static data | [Aud] no temporal field of any kind |

**Authors' dynamic-gesture work** ([`ai-forever/dynamic_gestures`](https://github.com/ai-forever/dynamic_gestures)):
hand detector + OC-SORT tracker + per-crop static classifier + a rule-based action controller over the recent
per-frame classifications (zoom, drag-and-drop, swipes, click). **No temporal dataset is released or used for
training**; temporal behaviour is hand-written logic over static predictions.

## 5. The 2D parity problem

- HaGRID: per hand 21 × [x, y] normalized by the (unknown) source width/height. No z, no confidence, no handedness,
  no image size, no body.
- Runtime [Code]: `RawTrackingFrame.hands[i].keypoints[name].image` — the same MediaPipe normalized coordinates, in
  the **unmirrored** frame, keyed by our keypoint names, plus `RawTrackingFrame.image {width, height}`.
  `MotionObservation` discards both. Preview mirroring is CSS only.
- Existing CanonicalHand preprocessing needs 3D joints (palm normal, 6D orientation, body-relative wrist) — not
  reproducible from HaGRID. Setting z = 0 would not be parity: runtime z is real, training z would be a constant.

**Consequence:** a separate, deterministic, image-space hand representation (“CanonicalHand2D”, name provisional),
fed from HaGRID by a HaGRID adapter and at runtime by a RawTrackingFrame adapter, both mapping **by joint name** into
`CANONICAL_HAND_JOINTS` order (the existing 21-name contract, reused, not modified).

## 6. Candidate 2D representations — mathematics

Notation: `p_i ∈ R²` normalized points (x right, y down), `d_i = p_i − p_0` (wrist-centred), MCPs 5, 9, 13, 17.
Relative to an isotropic image, the unknown source aspect acts as a positive diagonal map (up to uniform scale)
`A = diag(1, ρ)`, ρ = W/H, applied to every point of the image. Mirror: `F = diag(−1, 1)` (and x ↦ 1 − x in absolute
coordinates).

**[Math] Facts used below (each is a one-line check):**

1. Wrist centring removes translation exactly.
2. Dividing by `s = mean |d_mcp|` removes uniform scale exactly; it does **not** remove A (|A v| depends on v's direction).
3. **Sign preservation:** A has positive entries, so for any vector v the signs of v_x and v_y are unchanged; axis-aligned
   directions stay axis-aligned; within a quadrant the angle changes monotonically. Worst-case angular error for a
   ratio ρ is at θ = atan(√ρ): ρ = 1.78 → 16.3°, ρ = 1.65 → 14.3°.
4. **Mirror commutes with aspect:** `F A = A F` (both diagonal). Horizontal-flip augmentation is therefore exact no
   matter what the unknown aspect is.
5. **2D chirality** `c = sign det[d_5, d_17]`: `det(A M) = ρ det M`, ρ > 0 ⇒ c is invariant to aspect, rotation and
   uniform scale, and flips under F. Geometrically c = handedness XOR (palm facing camera) — it cannot separate the two.
6. **Oblique ("affine") basis.** Let `U = [u v]`, `u = d_9`, `v = d_5 − d_17`, and `c_i = U⁻¹ d_i`. For any invertible
   linear L applied to the whole image, `(L U)⁻¹ (L d_i) = U⁻¹ d_i`: the coefficients are **exactly invariant to every
   invertible linear map** — including A, but equally rotation, reflection, and shear. The earlier audit suggestion is
   therefore true *as stated for the coefficients*, with consequences that make it unusable alone:
   - rotation invariance ⇒ `like` and `dislike` (≈ 180° apart) become identical; orientation must be re-added;
   - reflection invariance ⇒ chirality is erased (fine for mirror-invariant classes, but it is information loss);
   - undefined when `det U → 0` (palm edge-on: common in `timeout`, `call`, side views); noise is amplified without bound
     near degeneracy, and **no degeneracy threshold on U can itself be aspect-invariant** (A changes the angle between
     u and v) — so the masking rule leaks aspect dependence back in;
   - it covers linear maps only: perspective and out-of-plane hand rotation are not linear in 2D.
7. **Similarity palm frame** (2D analogue of the existing 3D recipe): rotate so `d_9` points up, divide by s. Invariant
   to translation, rotation, uniform scale; **not** to A. In the hand's frame the image anisotropy becomes
   `R_θ A R_θᵀ` — a stretch along an axis that depends on the hand's orientation θ (upright hand: finger length vs palm
   width scaled by ρ; 45° hand: a shear). Magnitude between the two HaGRID modes ≈ 1.65–1.78×.
8. **Two-hand linear invariants** (same image ⇒ same L for both hands): `Δ_A = U_A⁻¹ (p_0^B − p_0^A)`,
   `M = U_A⁻¹ U_B` (4 numbers: relative rotation/scale/shear/reflection), `det U_B / det U_A` (signed area ratio; its sign
   is the chirality product). All exactly invariant to A — with the same degeneracy caveat as 6.

| feature family | translation | uniform scale | aspect A | mirror F | keeps like/dislike orientation | robustness |
|---|---|---|---|---|---|---|
| raw normalized p | ✗ | ✗ | ✗ | ✗ (augmentable) | ✓ | — |
| wrist-centred / s (image axes) | ✓ | ✓ | ✗ | augmentable | ✓ | good |
| similarity palm frame + image-axis orientation | ✓ | ✓ | ✗ (orientation-dependent distortion) | augmentable | ✓ via orientation channel (quadrant exact under A) | good; needs only `d_9 ≠ 0` |
| oblique-basis coefficients | ✓ | ✓ | **✓ exact** | **invariant** (erased) | ✗ (must be re-added) | poor near edge-on palms |
| chirality sign c | ✓ | ✓ | ✓ | flips | — | good except near-degenerate palms |

## 7. Single-hand representation (proposal R1, with R2 as ablation)

**R1 (recommended baseline).** Per hand, from the 21 named points:
- `shape`: the 20 non-wrist points in the 2D similarity palm frame (`d_9` → +y, divided by s): 40 values;
- `orientation`: unit direction of `d_9` in image axes (y flipped to up): 2 values — sign-exact under A (fact 3);
- `handMask`: 1 if the hand passes the image-only validity rule, else all zeros.

Validity rule (identical in both adapters, image-only, because HaGRID has no 3D): 21 finite points, `s` above a
minimum in normalized units, and the 2D palm-frame checks (the existing ratios `MIN_LONG_AXIS_RATIO`,
`MIN_SPREAD_RATIO` applied to 2D). Constants would live in one place and be written into parity fixtures.

Aspect handled by augmentation (§10); mirror by flip augmentation (§9). Distinguishes like/dislike (orientation sign),
point/one (orientation + shape), and finger articulation (shape).

**R2 (ablation).** R1's shape replaced or complemented by oblique-basis coefficients + chirality sign; same orientation
channel; degeneracy mask. Purpose: measure whether exact aspect invariance beats augmentation once edge-on hands are
masked. Decide by experiment, not by argument.

## 8. Two-hand representation

Frame-level input with **two hand slots ordered by image x of the wrist** (left-in-image first) — the only ordering
both HaGRID (no handedness) and runtime can reproduce identically. Runtime anatomical side and classifier handedness
are **not** inputs.

Per frame: `slotA` and `slotB` (each the §7 per-hand block with its own mask) plus a relational block, present only
when both masks are 1:
- `Δ = (p_0^B − p_0^A) / s̄` in image axes (s̄ = mean palm scale): 2;
- `log(s_B / s_A)`: 1;
- relative axis angle of `d_9` (cos, sin): 2;
- `pairMask`: 1.

R2 variant: Δ_A, M and the signed area ratio of §6.8.

Training views (proposal, to be confirmed): single-hand gesture images → gesture hand present, the co-occurring
no_gesture hand kept or randomly dropped (it is legitimately in the frame); secondary-negative views → that hand alone
(§3); two-hand classes → strict pairs only (both hands, distinct boxes). One-hand-only records of two-hand classes are
**excluded** (half a heart is neither a heart nor reliably "no gesture") — open decision.

[I] Alternative considered: per-hand classifier + separate pair classifier. Rejected as baseline because runtime
must then arbitrate between two heads; may be revisited.

## 9. Mirroring strategy

- HaGRID has no handedness and whether images were stored mirrored is undocumented; runtime feeds unmirrored frames.
- All 17 classes are semantically mirror-invariant (a left-hand like is a like; the three two-hand classes are
  symmetric).
- **Proposal:** horizontal-flip augmentation with p = 0.5 (exact under unknown aspect, fact 4), re-ordering slots after
  the flip. No handedness feature. Canonicalizing by chirality c (reflect when c < 0) is the deterministic alternative;
  it conflates handedness with palm-vs-back facing (fact 5), harmless only if no class depends on facing — kept as an
  ablation.

## 10. Aspect-ratio strategy

- **Cannot be recovered** per image from annotations [Aud][Doc]. Two anisotropy modes exist, strongly per-user
  (3,342 of 4,307 users in one mode vs 518 expected if independent) [Aud].
- **Correction to the audit interpretation:** the mode gap (≈ 0.5 in log ratio) corresponds to a relative anisotropy of
  ≈ 1.65–1.78× between the groups — e.g. 4:3 vs 3:4, or 16:9 vs 1:1 — **not** 16:9 landscape vs 9:16 portrait (that
  would be ≈ 1.15). Absolute aspects remain unknown.
- Runtime knows W/H. Runtime convention proposal: feed **raw normalized coordinates** (same formula as HaGRID) and make
  the model robust by training with random anisotropic scaling about the wrist, `log ρ_aug ~ U(−r, r)`, with r chosen
  to cover both HaGRID modes and the runtime camera. Before fixing r: calibrate by recording upright palms through the
  runtime and computing the same upright-palm log ratio in raw normalized coordinates (we know W/H there), to locate
  the runtime relative to the two HaGRID modes.
- R2 (§7) is the invariant alternative; compare.

## 11. Runtime architecture

| | A. adapter reads `RawTrackingFrame` | B. extend `MotionObservation` with image-space hands |
|---|---|---|
| cleanliness | ML branch reads the tracker-neutral layer it needs; observation/puppet path untouched | widens a puppet-facing type with ML-only data |
| MediaPipe coupling | none: `RawTrackingFrame` "contains no provider types", keypoints use our names [Code] | none, but normalizer must carry data it does not use |
| offline/runtime parity | raw frames are already recorded as fixtures (`tests/fixtures/tracker-frames/*.raw.json`) | requires re-recording / schema change |
| testability | pure function `RawTrackingFrame → CanonicalHand2DFrame`, like `runtimeHandAdapter` | touches `MotionNormalizer` and its tests |
| alternate trackers | any tracker that fills `RawTrackingFrame.image` works | same, plus normalizer changes |
| synchronisation | `TrackingRuntime` already publishes `raw` and `observation` together per step [Code] | single stream |

**Recommendation: A**, shaped as `tracker → RawTrackingFrame → HandGesture2DAdapter (ML-owned) → CanonicalHand2DFrame
(our joint names/order, image-normalized x/y, image size, per-hand validity, frame timestamp/session) → deterministic
2D preprocessing → model`. The HaGRID adapter produces the same `CanonicalHand2DFrame`. MediaPipe field names stop at
`src/tracking/mediapipe`; the model contract is the CanonicalHand2D spec + preprocessing version. Parity note: runtime
de-duplication and side tracking happen before the adapter; the adapter must ignore anatomical side and re-order by
image x.

## 12. Split / leakage policy (future manifest rules)

1. Keep the **official split** (the split directory of each record). Never re-split.
2. **Drop every record with empty `user_id`** (7,136, all train; 0.87 % of train). Their identity is unknown, so they
   could belong to val/test subjects; the official split itself counts them as one subject.
3. **Drop the 2 cross-split users from train** (keep test/val intact for comparability):
   `227a878270f058549727f4b10c21eed5`, `ffdb60611fd6e01dc4e170e37e38ed5f`. Rule: any user id present in val or test is
   removed from train.
4. Any internal tuning split is drawn from train **by user**, never by image.
5. Optional per-(user, class) cap for training draws to stop prolific users dominating; evaluation always uses all
   eligible val/test samples.
6. The manifest records, per sample: split, source file, image id, box index/slot, association status, user hash,
   provenance (`gesture | dedicated_ng | secondary_ng`), rule version — and a summary of every exclusion with counts.
   Raw annotations are never modified.
7. Val is small in users per class (~450); report per-class metrics with user-level bootstrap intervals; touch test only
   for final comparisons.

## 13. Temporal-data research

| candidate | source / access | size | content | 21-pt hands? | overlap with V1 | temporal usefulness |
|---|---|---|---|---|---|---|
| **IPN Hand** | Google Drive, no registration; CC BY 4.0 | 4.6 GB mp4 (640×480, 30 fps); 200 videos, 50 subjects, ~800k frames | 13 pointer/interaction gestures (point 1/2 fingers, clicks, throws, open twice, zoom) + 1,431 non-gesture segments, continuous recordings | run MediaPipe over video (Colab-feasible) | point/one partial; non-gesture segments = natural negatives | **high** for transitions, idle, real jitter; moderate semantic overlap |
| **Jester (20BN)** | Qualcomm developer account + research licence (non-commercial) | 22.8 GB, 148,092 clips, 27 classes, 12 fps JPG, **100 px high**, > 3,300 actors | Thumb Up 5,457, Thumb Down 5,460, Stop Sign 5,413, No gesture 5,344, Doing other things 12,416, Shaking Hand, swipes, zooms | run MediaPipe; low resolution is a real risk — validate on a sample first | like, dislike, palm(≈stop), no_gesture | **high** semantic fit (performed-and-held static gestures, real negatives), licence/resolution friction |
| DHG-14/28 / SHREC'17 | academic site (availability unverified) | 2,800 sequences, 20–28 subjects, 30 fps | 14 dynamic gestures (grab, tap, pinch, rotations, swipes, shake) | 22-joint depth-camera skeleton, 2D + 3D (convertible to 21 by name, different sensor noise) | none | future dynamic classes only |
| Google ISLR (Kaggle asl-signs) | Kaggle account + competition rules | 40 GB archive / 57 GB, 94,481 sequences, 21 signers, 250 ASL signs | MediaPipe Holistic landmarks already extracted (x, y, z normalized) | yes (MediaPipe) | none; sign hand shapes overlap our classes ⇒ unsafe as negatives | possible pretraining of temporal dynamics only |
| EgoGesture, NVGesture, ChaLearn IsoGD/ConGD | request forms (not verified) | — | — | run MediaPipe | low | not pursued now |
| HaGRID dynamic_gestures | Apache-style licence | — | method only | — | — | **no data**; shows static-classifier + temporal-logic approach |
| **Own runtime recordings** | our pipeline (`RawTrackingFrame` sessions) | small | the 17 classes performed, held, released; idle; transitions | exact runtime representation | full | **highest parity**; needs collection effort and multiple people |

## 14. MLP vs LSTM — experimental implications

All 17 V1 classes are **static poses**. A single valid frame is in principle sufficient to recognise any of them. What
an LSTM could legitimately learn over `[T, F]`:
- temporal consistency under per-frame landmark jitter and dropouts (masks);
- onset / hold / release: deliberate held gestures vs a single accidental matching frame;
- rejection during transitions between gestures;
- later, motion-defined classes (wave, swipe) — none are in V1.

None of these signals exist in HaGRID. An LSTM trained on HaGRID alone would see either T = 1 (the comparison with an
MLP is then degenerate) or fabricated sequences (forbidden). **Training an LSTM for the 17 static classes is not yet
methodologically justified.**

Options:
- **A. static first, temporal later** — honest, but with T = 1 the MLP/LSTM comparison is meaningless.
- **B. genuine sequences of the same gestures** (performed and held, with transitions and idle) — the only data on
  which a temporal model has something to learn for V1.
- **C. (recommended) two stages sharing one contract.** Stage 1: per-frame representation (§7–8) and a static
  per-frame classifier trained on HaGRID (pose knowledge, many users). Stage 2: temporal models trained and evaluated
  on genuine sequences (own runtime recordings first; IPN Hand and, if licence/resolution allow, Jester as
  supplements). In stage 2 the MLP (flattened) and the LSTM receive the **identical** `[T, F]` window — F being
  either the raw per-frame features or the frozen stage-1 per-frame outputs — with the same T, rate, masks and
  preprocessing. A **static baseline** (stage-1 classifier + deterministic smoothing / hold rule) is mandatory; the
  LSTM is only justified by beating it on held-gesture accuracy, transition false positives and latency.

## 15. Remaining decisions before implementation

1. Confirm the 17-id contract above (ids frozen only when a manifest is first created).
2. Frame-level two-slot input (§8) vs per-hand + pair heads; and whether one-hand-only records of two-hand classes are
   excluded (proposed) or used.
3. R1 (similarity frame + augmentation) as baseline with R2 (oblique/invariant) as ablation — confirm.
4. Mirror: flip augmentation (proposed) vs chirality canonicalization.
5. Aspect: augmentation range r — after a runtime calibration recording of upright palms.
6. no_gesture budget k, dedicated weighting, and whether any out-of-contract HaGRID gestures become curated hard
   negatives.
7. Runtime architecture A (proposed) — confirm before any `src/` change.
8. Temporal data plan: own recording protocol (who, how many people, classes, hold/transition/idle script), and whether
   to use IPN Hand (CC BY 4.0) and/or Jester (non-commercial licence, 100 px frames).
9. The external landmark-source question stays open (MediaPipe version undocumented); plan a check by running the
   runtime MediaPipe on a few held poses and comparing feature distributions with HaGRID.
10. Correct the aspect interpretation sentence in `hagrid-v2-audit.md` §9 (see §10 here).

## Sources

- HaGRID repository: https://github.com/hukenovs/hagrid
- HaGRIDv2 paper (arXiv 2412.01508): https://arxiv.org/html/2412.01508
- HaGRID v1 paper (arXiv 2206.08219): https://arxiv.org/html/2206.08219
- Dynamic gestures (authors): https://github.com/ai-forever/dynamic_gestures
- MediaPipe Hands output definitions: https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/hands.md
- IPN Hand: https://gibranbenitez.github.io/IPN_Hand/ , https://github.com/GibranBenitez/IPN-hand
- Jester download instructions (Qualcomm): https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/qualcomm-ai-research-jester-download-instructions-v2.pdf
- DHG-14/28 / SHREC'17: https://arxiv.org/pdf/1708.03278
- Google ISLR (Kaggle): https://www.kaggle.com/competitions/asl-signs/
