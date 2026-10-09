# Hand Gestures V1 — HaGRID manifest + static feature export (dataset v1)

Training data for the FIRST static hand-gesture classifier. No model is trained here. Inputs: the local HaGRIDv2
annotation JSON (`annotations/`, read-only, no images). Geometry: the frozen 2D path
([`hand-gesture-2d-foundation.md`](../../../docs/perception/hand-gesture-2d-foundation.md)); design: [`hand-gestures-v1-design.md`](hand-gestures-v1-design.md).

```
annotations/<split>/<source>.json ─ stream ─► policy (class / user / leakage) ─► adaptHagridSample ─► CanonicalHand2D
        (research/hand-gestures/dataset)                                              (research/hand-gestures/hagrid)
   ─► buildHandGestureStaticFeatures (R1, src/perception/handGestures/model) ─► F = 92 float32 ─► artifacts/hand-gestures-v1/
```

The exported features are produced by the same TypeScript code the browser runs (no Python port, no second
implementation; asserted by tests and by re-deriving real rows from their source records).

## Versions

| | value | where |
|---|---|---|
| classes | `HAND_GESTURES_CLASSES_VERSION = 1` (17 classes) | `src/perception/handGestures/model/contract.ts` |
| CanonicalHand2D / R1 / F | `HAND_2D_SCHEMA_VERSION 1`, `HAND_2D_PREPROCESSING_VERSION 1`, `HAND_GESTURE_FEATURES_VERSION 1` | `src/perception/versions.ts` |
| dataset / exporter | `hand-gestures-v1`, `datasetVersion 1`, `exporterVersion 1` | `research/hand-gestures/dataset/hagridV1Writer.ts` |

All of them, the frozen policy, the sampling config and the sha256 of every source annotation file are written to
`artifact.json` — enough to know exactly what a model was trained against.

## Class contract (frozen)

| id | class | kind | HaGRID source | | id | class | kind | HaGRID source |
|---:|---|---|---|---|---:|---|---|---|
| 0 | no_gesture | background | `no_gesture` boxes (see provenance) | | 9 | rock | single | rock |
| 1 | like | single | like | | 10 | call | single | call |
| 2 | dislike | single | dislike | | 11 | one | single | one |
| 3 | fist | single | fist | | 12 | four | single | four |
| 4 | palm | single | palm | | 13 | grip | single | grip |
| 5 | peace | single | peace | | 14 | hand_heart | two-hand | hand_heart only (never hand_heart2) |
| 6 | ok | single | ok | | 15 | take_picture | two-hand | take_picture |
| 7 | point | single | point | | 16 | timeout | two-hand | timeout |
| 8 | middle_finger | single | middle_finger | | | | | |

Every other HaGRID source (holy, hand_heart2, stop, three, …) is excluded: never relabelled, never no_gesture.
`contract.ts` is the only source file allowed to spell gesture class names (architecture test: pure data, no logic).

## Policy

- **Splits**: official `train` / `val` / `test` directories; nothing is moved; no tuning split yet.
- **Missing user**: records with missing/empty `user_id` are dropped (all are in train: 777 `middle_finger` records).
- **Leakage**: val/test are authoritative. Users seen in ANY val/test record (any source) are removed from train
  (1 train record: user `227a8782…`). The other cross-split user (`ffdb6061…`) has train records only in an excluded
  source. Post-filter intersections are asserted empty (train∩val, train∩test, val∩test); a val∩test overlap aborts.
- **Single-hand sample**: the record's one gesture-labelled box must own exactly one geometrically associated,
  non-duplicate, valid landmark set. Exported alone → slot A, slot B and pair zero (a co-occurring no_gesture hand
  does not make it two-handed). Two gesture boxes → rejected (`multipleGestureBoxes`).
- **Two-hand sample**: exactly two boxes, both gesture-labelled, each owning a distinct valid set; slots ordered by
  wrist image x; one usable hand → rejected (never downgraded, duplicated, synthesized or relabelled).
- **no_gesture provenance** (one hand per sample): `dedicated_no_gesture` = every box of the dedicated
  `no_gesture` file; `secondary_no_gesture` = every `no_gesture` box inside a record of the 13 V1 single-hand files,
  associated geometrically to that box. Each passes the same validity + R1 path.
- **No augmentation** in the artifact (mirror / aspect transforms are training-time).

## no_gesture selection (sampler `default-v1`)

The manifest keeps ALL eligible no_gesture rows; a selection picks rows (`research/hand-gestures/dataset/noGestureSampler.ts`):

```json
{ "name": "default-v1", "seed": 20261004,
  "budget": { "kind": "gestureMedianMultiple", "multiple": 1 },
  "dedicated": { "policy": "all" },
  "secondary": { "order": "userFirst", "stratifyBySourceClass": true } }
```

Per split: budget = round(1 × median eligible count of the 16 gesture classes); all dedicated rows; the rest from
secondary, user-first (round r: every user with candidates gives one row, users in SHA-256(seed, r, user) order),
interleaving each user's source gesture classes. Deterministic; other budgets: `--multiple`, `--seed`. Gesture classes
are not balanced (all eligible rows selected). The 1 × median ratio is a starting point, not a tuned value.

## Artifact (`artifacts/hand-gestures-v1/`, gitignored)

| file | content |
|---|---|
| `artifact.json` | versions, frozen policy, sampling config, source files (bytes, sha256, records), sha256 of every artifact file |
| `manifest/<split>.jsonl.gz` | one JSON object per **eligible** row; line i ↔ feature row i |
| `features/<split>.npz` | `X` `<f4 [N, 92]`, `y` `<i8 [N]` (class id), `provenance` `|u1 [N]` (0 gesture, 1 dedicated, 2 secondary), `handCount` `|u1 [N]` |
| `selections/default-v1.npz` | per split `<i8 [K]`: selected row indices, ascending |
| `selections/default-v1.json`, `report.json`, `SUMMARY.md` | config + counts, full statistics and rejection accounting |
| `python/hand_gestures_v1_dataset.py` | reference loader (NumPy only) |

Manifest row: `row, sampleId (<split>/<source>/<imageId>/<box[+box]>), split, classId, className, provenance,
sourceClass, sourceFile, imageId, userId, boxIndices, landmarkSetIndices, handCount`.
NPZ = zip of NumPy `.npy` v1.0, little-endian, C order, fixed timestamps (byte-identical re-exports).
**Row order** per split: classId, sourceFile, imageId, provenance (gesture < dedicated < secondary), boxIndices.

```python
import sys; sys.path.insert(0, ROOT + "/python")
import hand_gestures_v1_dataset as hg
hg.verify_checksums(ROOT)
train = hg.load_split(ROOT, "train")                    # selection "default-v1"; selection=None → all eligible rows
train.X, train.y, train.sample_ids                      # float32 [N, 92], int64 [N], list[str]
```

## Export run (2026-10-04)

`node research/shared/run-ts.mjs research/hand-gestures/dataset/export-hagrid.ts annotations artifacts/hand-gestures-v1`:
102 files / 1,086,158 records streamed in 28 s, peak RSS 1.72 GiB (guard 2 GiB), artifact 119 MB.
A second full run produced byte-identical files; 887 real val rows re-derived from their source records matched
the stored features bit-for-bit. Exported features: 0 NaN, 0 ∞, 0 all-zero rows, 0 mask/handCount mismatches.

| split | eligible rows | selected rows | users (selected) |
|---|---:|---:|---:|
| train | 410,511 | 366,948 | 37,729 |
| val | 51,959 | 46,003 | 2,811 |
| test | 84,790 | 76,357 | 4,074 |

Per-class / per-split candidates, removals, rejections, eligible and selected counts: `SUMMARY.md` / `report.json`.

## Known limitations (carried into training)

- **Single-hand rows never show the other hand**, while a live frame may contain both hands (the runtime adapter
  represents every detected hand). How runtime frames are presented to this model (e.g. one model call per hand,
  plus the two-hand frame) must be decided before runtime integration.
- The shared validity rule (degenerate palm: scale < 1e-4, or wrist→middle MCP < 0.25 palm scale) rejects 286 `point`
  and 93 no_gesture samples (likely foreshortened palms); the same rule applies at runtime, so such views produce no input.
- Two-hand classes are limited by missing landmarks in HaGRID (timeout: 4,422 train pairs).
- Val has few users per gesture class (~420–490; call 1,241): per-class validation metrics are noisy.
