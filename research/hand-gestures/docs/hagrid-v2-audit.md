# HaGRIDv2 annotation audit (v2)

Machine-readable result: [`hagrid-v2-audit-v2.json`](hagrid-v2-audit-v2.json) (auditor `research/hand-gestures/training/audit_hagrid.py`,
`AUDIT_VERSION = 2`). The older [`hagrid-v2-audit.json`](hagrid-v2-audit.json) is the crashed v1 run: kept for history
only — its user statistics are wrong (all records without `user_id` were merged into one fake user).

Scope: the raw `annotations/` directory only (no images). `annotations/` is immutable input; nothing was written there.

Legend used below: **[M]** directly measured by the audit · **[D]** derived arithmetic on measured counts ·
**[I]** interpretation · **[Q]** unresolved.

## Run

| | |
|---|---|
| Date | 2026-10-02, one sequential single-process run, foreground, process lock held |
| Runtime | 130.5 s for 102 files / 4.05 GB (≈ 8.3k records/s, sha256 of every file included) |
| Peak RSS | 289 MiB (guard: 2048 MiB), no swap; per-file growth plateaued (85 → 263 MiB over train, +26 MiB over val+test) |
| Output | deterministic JSON, sorted keys, no timestamps |

History: auditor v1 built an n × n × 21 × 2 float64 tensor per (user, file) and treated every record without
`user_id` as one user (n = 5,026 in `train/thumb_index`), ran twice in parallel and exhausted a 16 GB machine.
v2 has no pairwise computation, keeps only counters / fixed-bin histograms / per-user sets, and aborts above a
peak-RSS ceiling. Regression tests: `research/hand-gestures/training/test_hagrid_annotations.py` (`CrashRegressions`).

## 1. Structure and schema

- **[M]** 34 annotation files per split (`train`, `val`, `test`) = 102 files, 4,051,876,818 B. 13 `.ipynb_checkpoints`
  copies (196.9 MB) are listed separately and excluded from every statistic.
- **[M]** Each file is one JSON object `{image_uuid: record}`; every one of the 1,086,158 records has exactly the keys
  `bboxes, hand_landmarks, labels, meta, united_bbox, united_label, user_id`, and `meta` has exactly `age, gender, race`
  (lists, one entry per annotated person).
- **[M]** `bboxes[i]`, `labels[i]`, `hand_landmarks[i]` have equal length in every record (0 `lengthMismatch`).
  Boxes are `[x, y, w, h]`, normalized to image width/height, top-left origin.
- **[M]** A landmark set is either 21 × `[x, y]` (1,308,352) or `[]` (195,781 = 13.0 % of boxes). No other length, no
  third coordinate, no non-numeric or non-finite value.
- **[M]** Coordinates: x ∈ [−0.118, 1.094], y ∈ [−0.039, 1.176]; 12,126 hands (0.93 %) have a point outside [0, 1]
  (truncated hands, as MediaPipe produces). Medians x = 0.49, y = 0.49.
- **[M]** No handedness, no landmark confidence, no image size, no body pose anywhere in the schema.
- **[M]** Image ids: 1,086,158 distinct random UUID4s (0 duplicates across files).
- **[M]** `user_id`: 546,347 × 32 hex, 532,675 × 64 hex, **7,136 missing (empty)** — all in train
  (`thumb_index` 6,359, `middle_finger` 777).

| split | records | users (real ids) | missing user_id | boxes | landmark sets | empty | usable hands |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 821,458 | 57,655 | 7,136 | 1,135,327 | 983,991 | 151,336 | 950,256 |
| val | 99,200 | 4,209 | 0 | 139,414 | 123,230 | 16,184 | 119,557 |
| test | 165,500 | 4,114 | 0 | 229,392 | 201,131 | 28,261 | 194,966 |
| **total** | **1,086,158** | 65,976 distinct | 7,136 | 1,504,133 | 1,308,352 | 195,781 | 1,264,779 |

"Usable" (audit definition, not a training decision): 21 valid points, associated to exactly one box, not a duplicate
of another landmark set of the same record, box labelled.

## 2. Source classes

**[M]** 34 source files. Single-hand files contain 1 box (gesture) or 2 boxes (gesture + one `no_gesture` box). Five
files are two-hand only (always exactly 2 boxes, both labelled with the gesture): `hand_heart`, `hand_heart2`, `holy`,
`take_picture`, `timeout`, plus non-candidates `thumb_index2`, `xsign`. `united_bbox` equals the union of the two boxes
to < 1e-6 for every two-hand class except `xsign` (mismatched in all 38,586 records; not a candidate).

**[M]** Gesture boxes with the same label twice in one single-hand record are negligible (≤ 9 per class).

## 3. Candidate Hand Gestures V1 — usable hands

| class | kind | train | val | test | total | train users | val users | test users | notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| no_gesture | background | 129,569 | 16,479 | 24,884 | 170,932 | 14,805 | 980 | 2,582 | 98.5 % secondary, see §4 |
| like | single | 22,749 | 2,946 | 4,924 | 30,619 | 7,370 | 447 | 766 | |
| dislike | single | 23,170 | 2,938 | 4,923 | 31,031 | 7,477 | 464 | 756 | |
| fist | single | 22,795 | 2,921 | 4,875 | 30,591 | 7,912 | 466 | 772 | |
| palm | single | 23,644 | 2,990 | 4,990 | 31,624 | 7,775 | 480 | 773 | |
| peace | single | 23,423 | 2,951 | 4,947 | 31,321 | 8,010 | 470 | 766 | |
| ok | single | 23,025 | 2,985 | 4,986 | 30,996 | 7,248 | 479 | 769 | |
| point | single | 26,851 | 2,754 | 4,574 | 34,179 | 5,200 | 440 | 1,729 | 3,400 empty landmark sets |
| middle_finger | single | 29,004 | 2,906 | 4,832 | 36,742 | 6,863 | 452 | 1,607 | 762 usable hands without user_id |
| rock | single | 23,813 | 2,952 | 4,939 | 31,704 | 6,834 | 424 | 810 | |
| call | single | 19,816 | 2,966 | 4,929 | 27,711 | 3,587 | 1,241 | 1,502 | |
| one | single | 23,521 | 2,957 | 4,937 | 31,415 | 6,662 | 484 | 806 | |
| four | single | 23,264 | 2,989 | 4,964 | 31,217 | 6,542 | 473 | 796 | |
| grip | single | 26,678 | 2,880 | 4,757 | 34,315 | 4,572 | 473 | 1,714 | 2,054 empty landmark sets |
| holy | two-hand pairs* | 2,604 | 295 | 461 | 3,360 | 1,183 | 130 | 336 | 8.5 % of records |
| hand_heart | two-hand pairs* | 18,221 | 2,587 | 4,199 | 25,007 | 3,047 | 488 | 1,330 | 84.6 % |
| take_picture | two-hand pairs* | 10,426 | 1,764 | 2,566 | 14,756 | 1,927 | 336 | 985 | 51.3 % |
| timeout | two-hand pairs* | 4,422 | 607 | 1,148 | 6,177 | 1,464 | 233 | 625 | 20.8 % |
| *(hand_heart2)* | *investigate* | *7,260* | *1,007* | *1,538* | *9,805* | *1,572* | *217* | *720* | *30.7 %* |

\* two-hand rows count **strict pairs** (both hands usable, associated to different boxes); users = users with ≥ 1 pair.
Single-hand rows count usable hands carrying the label (all from the class's own file). Every single-hand class also
contains 4,376–10,193 secondary `no_gesture` hands. **[D]** Single-hand usable hands in single-box images: 69 % (grip) – 81 % (call)
of each class.

## 4. no_gesture

| | train | val | test | total |
|---|---:|---:|---:|---:|
| **[M]** dedicated (`no_gesture.json`) records | 1,464 | 200 | 500 | 2,164 |
| dedicated boxes / usable hands | 1,928 / 1,796 | 242 / 224 | 637 / 587 | 2,807 / 2,607 |
| dedicated users | 829 | 141 | 383 | |
| secondary boxes (inside the 26 single-hand gesture files) | 152,475 | 19,169 | 28,749 | 200,393 |
| secondary usable hands | 127,773 | 16,255 | 24,297 | 168,325 |
| secondary users | 14,594 | 904 | 2,364 | |
| secondary usable hands without user_id | 1,287 | 0 | 0 | 1,287 |

- **[M]** Secondary `no_gesture` hands come from all 26 single-hand source files (4,376–10,193 each); none from the
  two-hand files. They are usually far from the gesture hand (wrist distance median 8.9 palm scales, p5 4.5) and
  similar in size (palm-scale ratio median 0.87).
- **[M]** 2D extended-finger count of secondary no_gesture hands: 4 fingers 65 %, 0 fingers 13 %, 1–3 fingers 22 %.
- **[I]** Secondary negatives are mostly the *other, relaxed hand* of a person performing a gesture: many users and
  backgrounds, but a narrow pose family (open/relaxed, away from the gesture hand). Few examples of transitional or
  near-gesture hands. Dedicated `no_gesture` is tiny (1.5 % of all no_gesture hands).
- **[I]** Open relaxed hands overlap visually with `palm` / `four`; label noise between them is plausible. **[Q]**

## 5. User splits

- **[M]** Real user ids only: train 57,655, val 4,209, test 4,114.
- **[M]** train ∩ val = 0, val ∩ test = 0, train ∩ val ∩ test = 0, **train ∩ test = 2**:
  `227a8782…` (train `middle_finger`, test `hand_heart`) and `ffdb6061…` (train `hand_heart2`, test `hand_heart`).
- **[M]** 7,136 train records (0.87 % of train, 0.66 % of all records) have no `user_id` and cannot be checked.
- **[I]** The official split is person-disjoint up to 2 users (negligible, removable). Val has only ~420–480 users for
  most classes (but 1,241 for `call`), so per-class validation metrics will be noisy.

## 6. Two-hand quality

| class | records | 2 landmark sets | both usable (strict) | lenient pairs | 0 landmarks | 1 landmark set | ambiguous,ambiguous | swapped (other,other) | box IoU ≥ 0.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hand_heart | 29,576 | 25,185 | 25,007 (84.6 %) | 25,184 | 1,232 | 3,159 | 60 | 0 | 1,689 |
| hand_heart2 | 31,986 | 11,022 | 9,805 (30.7 %) | 11,011 | 8,724 | 12,240 | 303 | 0 | 392 |
| holy | 39,402 | 18,163 | 3,360 (8.5 %) | 12,658 | 13,097 | 8,142 | 11,492 | 1,709 | 6,822 |
| take_picture | 28,767 | 15,903 | 14,756 (51.3 %) | 15,863 | 3,252 | 9,612 | 396 | 1 | 28,595 |
| timeout | 29,679 | 7,338 | 6,177 (20.8 %) | 7,287 | 9,457 | 12,884 | 867 | 7 | 625 |

No two-hand record lacks a `user_id`. Strict-pair geometry (palm-scale units; image-normalized, aspect not corrected;
pair ordered left-in-image first):

| class | wrist distance p5/p50/p95 | scale ratio p50 | relative axis angle p50 | chirality product mean | top finger pattern (L\|R) |
|---|---|---:|---:|---:|---|
| hand_heart | 2.3 / 3.7 / 5.1 | 0.90 | −68° | −0.94 | IMRP\|IMRP 63 % |
| hand_heart2 | 2.5 / 3.5 / 4.9 | 0.79 | −97° | −0.26 | IMRP\|IMRP 31 %, many `---P` |
| holy | 0.6 / 1.5 / 2.6 | 0.88 | −10° | −0.76 | IMRP\|IMRP 97 % |
| take_picture | 2.8 / 3.2 / 4.1 | 0.92 | ±167° | +0.91 | I---\|I--- 87 % |
| timeout | 2.3 / 3.0 / 4.5 | 0.70 | bimodal ±87° | +0.01 | IMRP\|IMRP 94 % |

- **[M] holy:** among records with two landmark sets, the mean point distance between the two sets is median 0.20
  palm scales (p25 0.10); 5,505 records are flagged as containing duplicate landmark sets; 11,492 have both sets
  ambiguous (claimed by the same box or by both boxes); 1,709 are cleanly swapped.
- **[I] holy:** most two-landmark holy records are either the same hand landmarked twice or two hands so overlapped
  in 2D that they cannot be told apart from landmarks alone. Strict pairs (3,360) are the cleanly separable subset
  (hands 1.5 palms apart at the wrist) and may under-represent tight palms-together poses.
- **[I] timeout:** 32 % of records have no landmarks and 43 % only one set — MediaPipe (the presumed landmark
  source) often fails on the T shape. The bimodal angles are the two possible "which hand is vertical" assignments
  after ordering by image x. Detection failures in the data likely mirror runtime detector failures (same model
  family) **[Q]**.

## 7. hand_heart vs hand_heart2

Both have identical annotation structure (2 boxes, same label in both boxes and in `united_label`). Geometry of strict
pairs differs systematically **[M]**:

| | hand_heart | hand_heart2 |
|---|---|---|
| fingertip distance between hands, median (thumb / index / middle / pinky) | 0.35 / 0.25 / **0.90 / 3.45** | 0.75 / 0.25 / **0.25 / 0.45** |
| hands with 4 extended fingers (2D) | 76 % | 49 % (0–1 extended: 32 %) |
| each hand's in-image axis, median (left / right) | +35° / −30° | +50° / −50° |
| relative axis angle, median | −68° | −97° |
| union box width/height, median (normalized) | 1.8 | 2.35 |
| chirality product mean | −0.94 | −0.26 |
| two-landmark mean set distance, median | 2.0 | 1.0 |
| strict-pair rate | 84.6 % | 30.7 % |

- **[I]** In hand_heart the hands touch at the index tips and thumbs while the middle/pinky tips are far apart
  (the classic two-hand heart with open fingers). In hand_heart2 *all* fingertips meet (middle and pinky tips
  0.25 / 0.45 palms apart) and fingers are more often curled — a different hand configuration.
- **[I] Verdict: A/B cannot be settled from landmarks alone.** The landmarks show two geometrically distinct
  poses (not one pose labelled twice), so they are not interchangeable source data; whether both should map to one
  semantic `hand_heart` is a product/semantic decision (option B is consistent with the name, not proven by data).
  hand_heart2 also has much worse landmark quality (27 % of records have no landmarks). Not merged. **[Q]**

## 8. Landmark ↔ box association

**[M]** Over all 1,308,352 landmark sets: own box 1,255,750 (96.0 %), the other box 9,378 (0.72 %), ambiguous 36,059
(2.76 %), no box 7,165 (0.55 %). Two-hand breakdown: see §6 (holy dominates both ambiguity and swaps).

**[I]** Index alignment is right ~96 % of the time and wrong in a small but real fraction; a training adapter must
associate landmark sets to boxes geometrically (containment + overlap tie-break, as the auditor does) and drop
ambiguous ones, never trust the index.

## 9. Aspect ratio / normalized-geometry modes

- **[M]** No image size or aspect anywhere in the annotations; it **cannot be recovered per image** from the
  annotation files.
- **[M]** Diagnostic: for upright open hands (palm, stop, peace, three, four; 118,301 hands), log(|wrist→middle MCP| /
  |index MCP→pinky MCP|) in normalized coordinates is bimodal (modes ≈ 0.1 and ≈ 0.6; 25.0 % in the upper mode).
- **[M]** Per user (4,307 users with ≥ 4 such hands): 3,342 users are entirely in one mode, versus 518 expected if
  the mode were independent of the user; mean majority-mode fraction 0.96. 32- vs 64-character user ids: 23.7 % vs
  25.1 % upper mode (no relation).
- **[I]** The modes are a per-user (likely per-device / orientation) property of how x and y were normalized, i.e.
  different source aspect ratios; the log gap (~0.5) is the size expected from portrait vs landscape-type differences.
  Per-image identification is impossible (3D foreshortening changes the same ratio). Distortion convention is
  reproducible (normalize by width/height on both sides), the distortion *distribution* is not.

## 10. Temporal information

**[M]** No timestamp, frame index, sequence id, video id or ordered capture identifier exists: record keys and `meta`
keys are fixed (above), image ids are random UUID4s. Same-user, same-file images whose landmarks fall in the same
0.01 grid cell: 115 of 648,905 single-hand images (0.018 %), 0 of 92,268 pairs; identical landmark sets within a file:
12.

**HaGRIDv2 annotations provide independent static observations and cannot directly provide genuine temporal
training sequences for the LSTM.**

## Unresolved

1. Keep `holy` (3,360 clean pairs, selection-biased) and `timeout` (6,177) in V1?
2. `hand_heart2`: separate source, merge into semantic `hand_heart`, or drop?
3. `no_gesture`: is the secondary "other relaxed hand" distribution sufficient, and how to balance 171k negatives
   against ~31k per gesture? Does it need runtime-recorded idle / transition negatives?
4. 2D representation: aspect-mode handling and mirror handling (no handedness in HaGRID).
5. Confirm from HaGRID's own documentation that `hand_landmarks` are MediaPipe output and which model version.
6. Temporal training data for the shared MLP/LSTM `[T, F]` contract (HaGRID gives none).
7. Policy for the 7,136 train records without `user_id` and the 2 train/test users.
