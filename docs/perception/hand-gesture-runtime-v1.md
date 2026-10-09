# Hand Gesture MLP V1 — browser runtime (diagnostic phase)

Frozen model: `public/models/hand-gestures/hand_gesture_mlp_v1.onnx` + `.metadata.json` (not modified; committed to the
repository — only `public/models/characters/` is generated and gitignored). Training: [`hand-gesture-mlp-v1.md`](../../research/hand-gestures/docs/hand-gesture-mlp-v1.md).

```
Webcam → MediaPipe Hands → RawTrackingFrame
   → canonicalHand2DFromRawFrame (src/perception/adapters/runtimeHand2DAdapter.ts)       ← production 2D path, unchanged
   → buildHandGestureStaticFeatures (src/perception/handGestures/model/hand2DFeatures.ts)      ← raw R1 F = 92
   → public/hand-gesture.worker.mjs (ONNX Runtime Web, /onnxruntime/ assets shared with body actions)
        normalization is INSIDE the graph (metadata normalizationEmbedded: true) → no TS standardization
   → logits [1, 17] → stable softmax (src/perception/handGestures/model/prediction.ts) → HandGesturePrediction
   → Hand cards / probability panel (src/components/live/) + Diagnostics → Hand model (src/components/diagnostics/HandModelTab.tsx)
```

| piece | file |
|---|---|
| metadata contract (fails closed) | `src/perception/handGestures/model/metadata.ts` |
| prediction / softmax / input summary | `src/perception/handGestures/model/prediction.ts` |
| worker client (one worker, one session, one request in flight, ids, timeouts) | `src/perception/handGestures/runtime/OnnxHandGestureBackend.ts` |
| runtime (cadence, latest-frame-wins, zero-hand handling, stale discard, timings) | `src/perception/handGestures/runtime/HandGestureRuntime.ts` |
| worker | `public/hand-gesture.worker.mjs` |
| debug UI | live Hand A / B / Pair cards + probability panel (`src/components/live/`), Diagnostics → Hand model (`src/components/diagnostics/HandModelTab.tsx`); see `docs/ui/developer-ui.md` |

## Behavior

- **Metadata validation** (before any worker exists): model id, version, SHA-256 format, input `[B, 92]` float32,
  output `[B, 17]` float32, `normalizationEmbedded === true`, class names/order = `contract.ts`, classes version,
  CanonicalHand2D / R1 / feature versions. The worker additionally checks the model SHA-256, the graph I/O names and
  (ORT `inputMetadata` / `outputMetadata`) shapes, and runs one probe before reporting ready.
- **Cadence**: default 12 Hz (1–30 Hz slider), checked every 33 ms; inference only on a NEW tracking frame.
- **Stale work**: one request in flight; while busy nothing is queued (counted as "skipped busy"); the next attempt
  uses the newest frame. Results arriving > 1000 ms after submission, or after a camera-session change, are discarded.
  Tracking older than 500 ms → "tracking stale", prediction cleared.
- **Zero valid hands** → "NO HAND INPUT": the model is not called; this is never reported as `no_gesture`.
- **One valid hand** → one single-hand hypothesis ("Hand A"; batch 1). **Two valid hands** → three hypotheses
  in ONE batched call `[3, 92]` → logits `[3, 17]`: Hand A alone, Hand B alone (each its own CanonicalHand2DFrame →
  production R1, so B is re-expressed in slot A), and the PAIR hypothesis (the canonical two-slot frame). A/B follow
  the pair frame's slot order (A = smaller wrist x, unmirrored). No routing policy: all hypotheses are shown;
  **live two-hand routing is still OPEN** (see below).
- **Raw output only**: no smoothing, no thresholds, no acceptance policy. The inspector shows top-1, top-2, margin,
  top-5, all 17 probabilities and an optional display-only threshold marker.
- **Errors**: counted; three consecutive failures or a dead worker → model error with a retry button. Tracking is
  never blocked.
- **Timings**: CanonicalHand2D + R1 (main thread), worker round trip, ONNX `session.run`, total latency, mean ONNX
  time, requested vs actual rate, prediction age.

## Known open issue — two-hand routing

Single-hand classes were trained with slot B and the pair block empty. A live frame with a single-hand gesture and
another visible hand is out of that distribution. Smoke evidence (shipped ONNX, Python ORT): a frame built from a
thumbs-up hand plus a victory hand placed next to it is predicted as `take_picture` with probability ≈ 1.0. Manual
webcam testing confirmed it: arbitrary two-hand configurations tend to become `hand_heart` in the pair hypothesis
(no "two hands, no gesture" class exists). The runtime now exposes Hand A, Hand B and Pair side by side (inspector and
the always-visible LIVE PREDICTIONS strip) to collect evidence for a routing rule; nothing hides or overrides results.
