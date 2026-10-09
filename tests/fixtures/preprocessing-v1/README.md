# Preprocessing V1 parity fixtures

Golden input/output pairs of the shared ML preprocessing (spec: `docs/perception/phase-1.5.md`).
This folder = `PREPROCESSING_VERSION 1` (with body/hand schema 1). Generated and verified bit-for-bit by
`tests/perception/preprocessingParity.test.ts`; regenerate only with a version bump (into a new `tests/fixtures/preprocessing-v<N>/`):

```
ML_FIXTURES_UPDATE=1 npx vitest run tests/perception/preprocessingParity.test.ts
```

- `contract.json` — versions, every constant, joint orders, parents, tensor layouts.
- `<case>.json` — `{ fixture, kind, description, versions, input, expected }`.

| kind | input | expected |
|---|---|---|
| `bodyWindow` | `anchorMs, endIndex, spec{length,stride}, frames[]` | `gridIndices, timestampsMs, normalization, fill, tensors{positions[T][15][3], mask[T][15], root[T][3], rootMask[T]}` |
| `bodySequences` | `spec, frames[]` (several `sequenceId`s) | per sequence: `anchorMs, endIndex, window` |
| `handFrame` | `frame` | `local[21][3], orientation[6], handMask[1], palmScale` |
| `handWindow` | `anchorMs, endIndex, spec, side, handFrames[], bodyFrames[] \| null` | `gridIndices, timestampsMs, bodyNormalization, palmScale[T], tensors{local, orientation, handMask, wrist, wristMask}` |

Body frame: `{ timestampMs, sequenceId, joints: [{position:[x,y,z], confidence, valid}] × 15, translation }`.
Hand frame: `{ timestampMs, sequenceId, side, valid, joints: [[x,y,z]] × 21 | null, placedInBodyFrame, trackId }`.

A future pytest suite loads each file, runs the Python port on `input`, and asserts: tensors equal
`np.float32(expected)` within `atol=1e-6`; masks, grid indices and booleans exactly; float64 metadata
(`scale`, `yawCos`, `yawSin`, `yawRad`, `palmScale`, `timestampsMs`) within `rtol=1e-12`.
