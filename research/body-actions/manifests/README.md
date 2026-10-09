# Body Actions V1 (frozen)

NTU RGB+D 60, 17 body actions, subject-disjoint train / validation / test. Contract: `docs/ml/body-actions-v1.md`.
Recording stems only; the NTU files stay in the immutable local NTU folder (`<ntuRoot>/<stem>.skeleton`).
Regenerate: `node scripts/ntu/run-ts.mjs scripts/ntu/body-actions/export-frame-flags.ts` then
`python3 scripts/ntu/body-actions/freeze_manifests.py` (byte-identical output).
