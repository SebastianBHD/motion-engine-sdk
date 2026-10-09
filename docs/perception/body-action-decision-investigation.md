# Decision-layer investigation: strong raw predictions not accepted

## Evidence and scope

Inspected the existing pure `decide` function, its deterministic tests, every runtime reset/invalidation call site,
Prediction History capture, and the live UI subscription before editing. Ran the actual original function with the
reported probabilities and supplied timestamps (used as evaluation times for reproduction). The stand example has
no timestamps, so its regression explicitly uses representative 250 ms intervals. Full distributions were not
provided; remaining probability was spread over other classes. This cannot affect the main release finding: e.g.
99.7% sit necessarily puts clapping below the 65% retention threshold.

Defaults remain enter **85%**, retain **65%**, confirmation **3**, release **600 ms**, cooldown **500 ms**.
No ONNX/model, preprocessing, encoding, standardization, canonical or temporal/tracking changes were made.

## Original state machine and reproduced failures

1. With an accepted action, `decide` returned immediately from the retention/release branch. It **never counted a
   different raw candidate while the old action was active**, including during release.
2. Release returned `emptyDecision()` and started a **global** cooldown; the releasing evaluation did not count.
3. During that cooldown, **every class** was blocked and candidate/count reset. New evidence only began after expiry.
4. `decide(null)` on missing/rejected/stale input also returned empty state with `now + cooldownMs`, even when no
   accepted action existed. Repeated invalidations restarted the global deadline. The runtime calls this for no
   body, preprocessing rejection, missing latest model timestep, stale tracking/results, and failures.
5. Settings and session changes reset state. In-flight obsolete outputs are discarded. Those semantics still apply.
6. UI reads `decision.detected`; raw history copies that same decision's detected value at inference completion.
   There was no separate UI threshold or mapping found. A displayed older action during its release delay was the
   actual internal state, not evidence of a UI mismatch.

### Sit: exact supplied timing under the original defaults

Starting with clapping accepted:

| Evaluation (s) | Raw sit | Original detected | Original sit count / why |
|---:|---:|---|---|
| 500.56 | 82.9% | clapping | 0; start clapping release (sit also below enter) |
| 501.05 | 99.7% | clapping | 0; candidate ignored during release |
| 501.56 | 99.6% | none | 0; release returns empty state, global cooldown until 502.06 |
| 502.05 | 99.9% | none | 0; still inside global cooldown by 10 ms |
| 502.52 | 97.0% | none | 1; first counted sit prediction |

This reproduces the observed non-detection. Those are input-window times in the user's history, whereas runtime
deadlines use monotonic completion times; near-boundary results may shift with latency/timer jitter. The underlying
evidence loss does not depend on that 10 ms boundary: evidence during release was always ignored.

### Kick: distinguish proven behavior from missing evidence

From a **clean No Action state**, `[97.1%, 94.4%, 91.4%]` at `[155.05,155.55,155.81]` already reached kick on the
third evaluation in the original code. Therefore those probabilities alone do not prove a counter bug.

A reproducible failure with exactly those probabilities is an invalid-input reset at 154.95: the old global cooldown
blocks 155.05, then 155.55 and 155.81 reach only 1/3 and 2/3. A prior release, a reset between the recorded predictions,
a higher configured threshold or required count could also explain non-detection. The old history did not capture
those facts, so the precise cause of the user's individual kick recording **cannot be established retrospectively**.
Adjacent inference-history rows can conceal intervening missing-data/preprocessing resets that produced no inference.
New diagnostics expose those resets and actual settings instead of assuming their cause.

### Stand: representative transition

At 250 ms intervals after clapping: staggering 93.1%, stand 87.9%, stand 99.0%, stand 98.7%, stand 88.2%, pick 88.5%.
Originally, clapping release ignored the challenger, then global cooldown suppressed the remaining stand evidence.
With the correction, the stand class change starts 1/3, the next evaluation reaches 2/3, and 98.7% reaches 3/3 at
release completion, transitioning to stand. This is a timing-explicit regression, not a claim that the user's
unspecified timestamps were exactly 250 ms apart.

## Classification of the issue and correction

The principal issue was **intentional-but-problematic state-machine semantics**, implemented as written and even
covered by an old global-cooldown test, but incompatible with preserving legitimate transitions. The empty-state
invalidation cooldown was an additional unnecessary blocking side effect. No evidence of an independent UI bug was
found. No threshold was lowered.

- Track above-enter challengers during the old action's release delay.
- Require N consecutive qualifying evaluations **and** completed release before switching. Recovery to retention
  cancels the release and challenger. Class changes/low confidence reset evidence normally.
- Preserve counts across release. Transition directly when both requirements are satisfied; otherwise retain the
  partial count in No Action until later evaluations qualify.
- Scope cooldown to each actually released class. Different classes are unaffected. Count evidence during the
  same-class cooldown, but require a fresh qualifying evaluation after expiry before re-entry.
- Invalid input still clears current acceptance/evidence immediately. It only starts a cooldown for an action that
  was actually active, and repeated invalidations never extend that deadline.
- Record full decision diagnostics and the latest evidence-reset reason/time in each raw history row.

On the supplied sit timing, corrected counts are 0,1,2,3,0: sit becomes accepted at **502.05**, even though clapping's
own re-entry cooldown still has 10 ms remaining. A clean kick is accepted at **155.81**. If missing input interrupts
kick between inferences, it correctly stays unconfirmed and the history now reports that reset and the resulting count.

## Files and validation

Changed: `src/perception/bodyActions/model/decision.ts`, `src/perception/bodyActions/runtime/BodyActionRuntime.ts`,
`src/components/debug/ActionRecognitionInspector.tsx`, `tests/bodyActions/bodyActionDecision.test.ts`,
`tests/bodyActions/bodyActionRuntime.test.ts`, `tests/browser/bodyActions.spec.ts`, and `docs/perception/body-action-browser.md`.
Added this investigation document.

The pure decision suite covers exact kick probabilities, supplied sit timing, representative stand transition,
interrupted evidence, class resets, release boundaries, recovery/retention, same/unrelated/overlapping cooldowns,
invalid-input reset behavior, timer-clock independence, immutable diagnostics and bounded transition history.
Runtime coverage verifies that terminal 3/3 and intervening missing-body/settings resets are captured in history.
Browser checks cover successful detection/diagnostic agreement and explanatory no-action history rows.

Verification after the correction: **491 TypeScript tests passed in 30 files**, including **19 pure decision-layer
cases**; both focused Chrome tests passed. `npm run typecheck` and `npm run build` passed. `npm run lint` reported
zero errors and the unchanged pre-existing unused `features` warning at `research/body-actions/dataset/export-features.ts:104`.
