# Motion Puppet developer UI — information architecture

Four surfaces with distinct jobs. The page with no panel open answers *what the camera sees, what the puppet does
and what both ML systems believe*; everything else is one click away and costs nothing while closed.

| Surface | Job | Where |
|---|---|---|
| **Main page** | primary live state + live model detail | header · live predictions · webcam + puppet · probabilities |
| **Settings** (right sheet) | every tunable variable, one control → one location | header → Settings |
| **Developer console** (bottom drawer) | what changed over time | header → Console |
| **Advanced diagnostics** (wide right sheet) | investigate the low-level pipeline | header → Diagnostics, or a card's *details* link |

Screenshots: `screenshots/` (`before-full-page.jpg` is the previous 4,225 px page; the new page with no panel open is
1,107 px at the same width).

## Main page

- **Live predictions** (`components/live/LivePredictions.tsx`): five fixed-height cards, large label + large probability.
  - *Tracking*: tracking mode (big), tracking-health badge (GOOD / PARTIAL / LOST / OFF), pose / hand FPS.
  - *Body*: raw top-1 + probability, `accepted: …` (highlighted when it differs from raw), readiness badge. When Body
    cannot run it says why: `WAITING · Missing: knees, ankles` + guidance, `ACQUIRING 320 / 400 ms`, clean-history
    progress `22 / 30 steps`, `OFF · Full Body required`, `MODEL ERROR`. A stale LAST RAW is never shown as current.
  - *Hand A*, *Hand B*, *Pair* (marked `hypothesis · not routed`; distinct info tone).
- **Webcam + puppet**: unchanged rendering; captions carry the legend and character credit.
- **Live model probabilities** (`components/live/ProbabilityPanel.tsx`): *All* shows Body / Hand A / Hand B / Pair side by
  side (17 compact rows each); a tab enlarges one model. Rows are in FIXED class order (no reordering → no layout
  shift); top-1 / top-2 / accepted are marked; bars are CSS `transform: scaleX`.

## One canonical representation per concept

| Concept | Canonical main-page form | Deeper forms (different jobs) |
|---|---|---|
| Body raw vs accepted | Body card | Console prediction rows; Diagnostics → Body (decision explanation) |
| Body readiness | Body card badge + missing regions / progress | Diagnostics → Body (per-joint ✓ ~ ✗ table); Console readiness transitions |
| Hand A / B / Pair | Hand cards | Probability panel; Diagnostics → Hand (input slots, timings) |
| Distributions | Probability panel | — (the old per-hypothesis top-5 lists, the 17-class table and the Body 17-class grid were duplicates) |
| Tracking health | Tracking card | Diagnostics → Overview / Tracking |
| Model status | card state (LOADING / MODEL ERROR) | Diagnostics → Body/Hand (error + retry, *About*) |
| Timings / counters | — | Diagnostics → Overview, Body, Hand |
| Tracking mode | Tracking card (read-only) | Settings → Tracking Mode (the only selector) |

All interpretation lives in view-models (`src/ui/viewModels/`: `body.ts`, `hands.ts`, `distributions.ts`,
`tracking.ts`); components only render them. `useStoreSelector` re-renders a component only when its selected
view-model changes (structural equality), so 30 Hz runtime publishes do not re-render static UI.

## Developer console

`ui/console/ConsoleStore.ts` (bounded to 1,000 entries; pause = stop recording with a dropped-event count; clear;
verbose flag) is fed by `ui/console/runtimeLogger.ts`, a passive listener attached for the app's lifetime.

Default logging policy: Body top-1 change, ≥ 25 pp confidence change and accepted transitions; Hand A / B / Pair top-1
change, appearance/disappearance; every readiness transition (with missing joints) and "inference resumed"; tracking
mode / camera session / tracking state / hand-input changes; model status; warnings when a window is not submitted
(once per blocking reason), raw cleared / kept as LAST RAW, stale results; errors; a performance summary every 5 s
(type hidden by default). **Verbose** logs every Body inference and Hand cycle.

Rows: time · type · source · summary; click to expand. Body prediction rows carry the full per-inference detail of the
former *Prediction History* (window, tensor fingerprint, top-5, decision explanation, exact model-input tables) — the
console supersedes that list (the runtime still keeps its bounded `predictionHistory`).

## Advanced diagnostics

Tabs (each mounted only while visible; detail views poll at 4 Hz):
*Overview* (camera/tracking metrics, model rates and latencies, Copy MotionFrame JSON) · *Tracking* (tracking inspector)
· *Body model* (readiness table, raw output, window & gate, scheduler counters, cadence & latency, acceptance decision,
model input of the latest inference, About) · *Hand model* (input slots + sketch, runtime, manual checklist, About) ·
*ML foundation* (canonical/window inspector) · *Recorder* (Body diagnostic recorder; the recorder instance is
app-lifetime, so closing the sheet never stops a recording).
