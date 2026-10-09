# Body Actions V1 — runtime diagnosis and live diagnostic recordings

Scope: diagnose Body V1 live behaviour without retraining. No ONNX, class map, threshold, Hand model/routing or
preprocessing contract was changed. Related: `body-action-browser.md` (runtime), `research/body-actions/docs/body-actions-v1.md` (training).

## 1. Frozen temporal contract (from source)

| | value | source |
|---|---|---|
| canonical grid | 30 Hz, anchored at the session's first observation | `perception/constants.ts`, `perception/temporal/grid.ts` |
| T / stride | 30 timesteps, **2 grid steps** between timesteps → 15 Hz model rate | `bodyActions/contract.ts`, metadata `windowLength`/`modelStride` |
| span | 1.933 s first-to-last (58 grid steps), 2.0 s nominal | `temporal/windowing.ts` |
| input | float32 `[1,30,64]`: 15 joints × [x,y,z,valid] + root [x,y,z,valid]; coordinates standardized × valid | `bodyActions/features.ts` |
| joints | pelvis, shoulderCenter, head, L shoulder/elbow/wrist, R shoulder/elbow/wrist, L hip/knee/ankle, R hip/knee/ankle | `canonicalBodySpec.ts` |
| normalization | origin shoulderCenter per step; scale = median 3D shoulder width (needs ≥ 15 valid steps in [0.15, 0.7] m); one yaw per window | `preprocessing/bodyNormalization.ts` |
| root | shoulderCenter + translation, mean-centred, same rotation/scale; needs ≥ 2 valid steps | same |
| interpolation | per channel, linear between valid samples ≤ 150 ms apart, never extrapolated | `temporal/resampler.ts` |
| validity | joint valid ⇔ finite ∧ visibility ≥ 0.5 ∧ body passed the plausibility gate; pelvis/shoulderCenter/head need both source joints | `adapters/runtimeBodyAdapter.ts` |
| output | logits `[1,17]`, labels in metadata order (pick up … falling down) | metadata |

**"Stride 2" is the spacing of timesteps inside a window, not the hop between windows.** Live windows end on even
grid indices, so a new unique window exists every 2 grid steps = **66.7 ms (at most 15 unique windows/s)**. The
earlier "new window every 66.7 ms" statement was correct; "133 ms" would be a 15 Hz grid with a hop of 2, which is not
the contract. (Training drew windows with random stride phase; evaluation hopped 5 source frames.)

Training frames are native, on-grid NTU 30 fps frames (no interpolation needed); Kinect "Inferred" joints count as
valid, so per-joint validity in training is ≥ 99.995 %. Live MediaPipe joints are invalid below visibility 0.5 —
per-joint masks that are essentially absent from training.

## 2. Was there a runtime regression? (Case A)

Measured with a deterministic MediaPipe-like stream (`tests/fixtures/bodyStream.ts`: jittered ~30 Hz timestamps,
legs flickering around the 0.5 threshold, 2 % single-frame dropouts) replayed through the pre-change runtime:

| pre-change, flicker stream | inferences | raw clears | windows whose tensor differed from 33 ms / 15 Hz |
|---|---|---|---|
| 33 ms poll / 12 Hz | 41 | 2 (single-frame "No valid body") | 0 |
| 83 ms / 12 Hz | 25 | 1 | 1 |
| 250 ms / 12 Hz | 17 | 0 | 1 |
| 33 ms / 4 Hz | 16 | 2 | 1 |
| 250 ms / 4 Hz | 17 | 0 | 1 |

Two runtime defects, both fixed:

1. **RAW flashing.** Every poll checked only the latest observation and cleared RAW + acceptance when that single
   frame had no valid body (also on "newest timestep missing", "preprocessing rejected", busy > 1 s). At 250 ms polls a
   dropout frame was rarely the latest one at poll time; at 33 ms polls it almost always was → the 250 ms → 33 ms
   change made RAW and accepted actions blink and reset far more often.
2. **Poll-dependent window content (edge case).** A window was built from every frame received so far, so its newest
   timesteps depended on how many later observations had arrived when the poll ran (per-joint validity near the
   threshold flips). Same end index, different tensor under different poll/cadence timing.

After the fix (causal window rule + explicit clear reasons): 0 tensor differences across 33/83/250 ms polls, 0
spurious clears; at 4 Hz, 33 and 250 ms polls evaluate the identical window set. Locked by
`tests/bodyActions/bodyRuntimeRegression.test.ts`.

**4 Hz vs 12 Hz:** does not change any window's tensor. It only changes which overlapping windows are evaluated and
displayed (B). Before the fix, slow polling also hid the dropout-clearing defect. Lower cadence must not be
claimed to be more accurate without labelled recordings. 12 Hz is not realizable on the grid (15/k Hz); the slider now
selects k.

Body + Hands: identical Body windows, logits and counters with or without the Hand runtime running (test). Live ↔
offline: recordings reproduce bit-identical tensors in TS and Python and identical logits (Python CPU ≤ 1e-4; browser
WASM vs Python CPU ≤ 2e-6 in the Playwright parity test).

## 3. Body V1 open-set behaviour (Case B — evidence so far)

The model is a 17-way closed set with no idle class: idle input must land on some action. A counterfactual on synthetic
idle streams through the real runtime + production ONNX (3 seeds, 46 windows each; synthetic neutral pose, so only the
masking effect is meaningful):

| legs / hips visibility | mean P(staggering) | raw top-1 |
|---|---|---|
| all visible | 0.02 | palms together / nod |
| legs flickering around 0.5 | 0.05 | nod / palms together |
| knees + ankles invalid | 0.10 | nod head / bow |
| **hips + legs invalid (upper body only)** | **0.62** | **staggering in 100 %** |

Upper-body-only framing (desk webcam) masks pelvis, hips, legs **and the root channel** (root validity follows the
hips). That pattern never occurs in NTU training and drives Body V1 to "staggering". This is the leading hypothesis
for idle → stagger. It must be confirmed on real recordings (`idle_partial_body` / `idle_sitting` vs `idle_standing`
with the whole body in frame). The analysis script's `--mask-probe` runs the same counterfactual on any recording.
Softmax confidence is not calibrated — a confident "staggering" on OOD input is expected, not evidence.

## 4. Live diagnostic recorder and analysis

Inspector → **Body diagnostic recorder**: choose a label (idle_standing, idle_sitting, idle_hands_visible,
idle_partial_body · stand, sit, clap, wave, jump, hop, point, kick, salute, palms_together, stagger_intentional ·
walking, random_movement, unknown · or custom) → Record → hold/perform for a few seconds → Stop → Download.
No video is recorded. The recorder only listens to runtime events (architecture test), so recording cannot change inference.

Format `motion-puppet/body-diagnostic-recording` v1 (JSON): label/group/expected class, contract, model hash, cadence
and acceptance settings, `sessions[]` (anchor + every consumed CanonicalBody frame incl. the 4 s pre-roll, compact
`j = 15 × [x,y,z,confidence,valid]`, `tr`), `windows[]` (identity, causal cutoff, sample count, FNV-1a tensor hash,
status/rejection, validity, normalization, motion, logits, probabilities, raw top-1, accepted action), raw clears,
runtime counters at start/stop.

```
python3 research/body-actions/training/analyze_body_recordings.py recordings/*.json --all-windows --mask-probe --json summary.json
```

It verifies reproduction (hash + logits + motion; exits 1 on mismatch), then per label: unique windows, statuses,
RAW top-1 distribution, mean/median class probabilities, mean/median staggering probability, MSP, margin, normalized
entropy, accepted distribution (policy, not quality), motion; an open-set table (idle/OOD vs known, AUROC per
signal) and a breakdown of windows whose raw top-1 is staggering. `--all-windows` evaluates every unique window offline.

Motion diagnostics (`perception/bodyActions/diagnostics/bodyMotion.ts`, mirrored in Python; never used for gating): pooled joint / upper /
lower / root speed (shoulder widths/s), root net displacement, pose temporal σ, joint / leg / root completeness,
mask flips.

## 5. Evidence still needed

Real recordings, ≥ 3 × 10 s each: idle_standing (full body in frame), idle_partial_body (hips out of frame),
idle_sitting, idle_hands_visible, stagger_intentional, plus 3–4 known actions and walking/random_movement. They should
answer: how often idle → staggering per framing; whether leg/hip completeness or motion separates idle from real
staggering; whether MSP/margin separate anything at all. These are the inputs for a Body V2 decision (no_action
negatives, live MediaPipe-domain data, stagger hard negatives) — not implemented here.

## 6. Tracking Mode and the Body Readiness Gate

Body V1 must not classify incomplete-body input. The single app-wide **TrackingMode** (`src/motion/trackingMode.ts`,
one `TrackingModeStore`, also driving puppet presentation and 3D camera framing) and model capability
(`src/runtime/capabilities.ts`) are separate:

| mode | pose | hands | Body Actions V1 | Hand Gestures V1 |
|---|---|---|---|---|
| Full Body (default) | on | on | only when the Full Body gate allows | whenever ≥ 1 valid hand |
| Upper Body | on | on | off — capability requires Full Body | on |
| Hands Only | on (see below) | on | off | on |

Pose stays on in Hands Only: `HandSideTracker` uses the plausibility-gated body as its strongest left/right evidence;
without it, side assignment falls back to classifier + temporal evidence, and the tracker keeps at most one hand per
side, so a side error can drop a hand. Correctness first; Body inference is what is disabled.

Gate (`src/perception/bodyActions/runtime/bodyReadiness.ts`), applied before submission, never to tensors:

- **Required:** all 15 CanonicalBody V1 joints (pelvis, shoulderCenter, head, both shoulders/elbows/wrists/hips/knees/
  ankles) valid under the existing adapter rule, **and** the root translation valid (its confidence is
  min(hips, shoulders)). Regions shown: head, shoulders, elbows, wrists, hips, knees, ankles, root.
- **Hysteresis on observation timestamps:** READY after ≥ 400 ms of uninterrupted complete frames (ACQUIRING meanwhile);
  an incomplete frame while READY → TEMPORARILY_PARTIAL; ≥ 300 ms of uninterrupted incomplete frames → NOT_READY.
- **Clean history (the temporal rule):** a window may be submitted only if readiness *as of its causal cutoff
  observation* is READY / TEMPORARILY_PARTIAL **and** the exact frozen window has every joint mask and every root mask
  = 1 over all 30 timesteps (`fullBodyWindowCoverage`). After stepping back into frame, the first submitted window
  therefore consists entirely of full-body history (≈ 1.93 s + ≤ 150 ms interpolation reach). Single dropouts bridged by
  the existing ≤ 150 ms interpolation keep a window clean; anything longer blocks it until it has left the window.
- **Readiness loss / mode change:** stop submitting, discard in-flight results, release the accepted action, keep raw
  only as LAST RAW with `rawStale` (`body_not_ready` / `tracking_mode`). It does not expire while stale; session/camera
  reset still clears it. Hands are never consulted or affected (architecture test + identical Hand inputs in tests).

Blocked windows are still built, fingerprinted and recorded (`blocked_tracking_mode`, `blocked_not_ready`,
`blocked_incomplete_window`, each with a `gate` decision). Recording format v3 records `trackingMode`,
`readinessPolicy`, `trackingModeChanges`, `readinessTransitions` (v2 named the same field `captureMode`; v1/v2
files are upgraded on read in TS and accepted by the Python analysis). The analysis reports the submitted share and the
blocking reasons per label. With `--all-windows` it also reports what the model would have said on blocked windows,
and staggering on clean windows only.
