# motion-engine-sdk

A framework-agnostic TypeScript browser SDK: webcam or video → MediaPipe pose + hands → continuous body/hand tracking
→ **Body Actions V1** (17 whole-body actions) and **Hand Gestures V2** (13 hand gestures) — entirely on-device.
No server, no frames or landmarks ever leave the browser.

The SDK reports *what it sees*. What a gesture *means* in your app is up to you.

## 1. Install

From the [GitHub release](https://github.com/SebastianBHD/motion-engine-sdk/releases/latest) (not on the npm registry):

```bash
npm install https://github.com/SebastianBHD/motion-engine-sdk/releases/download/v0.2.1/motion-engine-sdk-0.2.1.tgz
```

## 2. Copy the runtime assets (once, and after each SDK upgrade)

The engine loads MediaPipe, ONNX Runtime, two ONNX models and two Web Workers at runtime (~70 MB on disk, ~42 MB
downloaded by a browser). They ship inside the package; your app serves them:

```bash
npx motion-engine-sdk copy-assets public/motion-engine
```

Served at `/motion-engine/` by default (Vite and Next.js serve `public/` at the site root). Another location:
`createMotionEngine({ assets: { baseUrl: "/static/me/" } })`. The command is safe to re-run and never touches
unrelated files. Add it to your build (e.g. a `predev` / `prebuild` script) or commit the folder.

## 3. Simplest webcam example

```ts
import { createMotionEngine } from "motion-engine-sdk";

const engine = createMotionEngine();

engine.on("handGestureStart", (e) => console.log(`${e.hand} hand: ${e.gesture}`));
engine.on("bodyActionStart", (e) => console.log(`body: ${e.action}`));
engine.on("error", (e) => console.error(e.code, e.message));

await engine.startWebcam(); // asks for camera permission; loads models on first use
```

`createMotionEngine()` is synchronous and touches no browser API, so it is safe to import/create during SSR.
`await engine.load()` preloads everything before asking for the camera.

## 4. Tracking data

```ts
engine.on("tracking", (frame) => {
  const tip = frame.hands.right?.joints.indexTip;
  if (tip?.visible) moveCursor(tip.image.x, tip.image.y);   // normalized source-image coords
});

// or poll from your own render / game loop:
const frame = engine.getLatestFrame();
```

A `TrackingFrame` has `body` (19 joints: face points, shoulders → wrists, hips → ankles, derived `neck` and `pelvis`,
plus `facing` and an approximate `root`) and `hands.left` / `hands.right` (21 joints, wrist-relative `shape`, `palm`
orientation, `quality`, `trackId`). Every joint is a `TrackedPoint`: `image`, `world`, `visible`, `confidence`,
`velocity`.

## 5. Body actions

```ts
engine.on("bodyReadiness", (r) => showHint(r.status, r.missingRegions)); // e.g. "notReady", ["ankles"]
engine.on("bodyActionStart", (e) => …);  // { action, confidence, startedAt }
engine.on("bodyActionEnd", (e) => …);    // + endedAt, durationMs, reason
engine.getActiveBodyAction();             // polling
```

Actions: `BODY_ACTIONS` (pick up, throw, sit down, stand up, clapping, cheer up, hand waving, kicking something,
hopping, jump up, point to something, nod head / bow, salute, put palms together, cross hands in front, staggering,
falling down). Requires `trackingMode: "fullBody"` and the **whole body in view** (see limitations).

## 6. Hand gestures

```ts
engine.on("handGestureStart", (e) => …); // { hand: "left" | "right", gesture, confidence, trackId, startedAt }
engine.on("handGestureEnd", (e) => …);   // reason: released | replaced | handLost | trackChanged | stopped | error
engine.getActiveHandGestures();           // polling
```

Gestures: `HAND_GESTURES` (like, dislike, fist, palm, peace, ok, point, middle_finger, rock, call, one, four, grip).
Each hand is independent. `no_gesture` never produces events. A gesture starts once and ends once — "still active"
is state, not a repeated event.

## 7. External video

```ts
const video = document.querySelector("video")!;   // your element: file, stream, canvas capture…
await engine.startVideo(video);                    // you control playback; frames are processed while it plays
```

Cross-origin media must be CORS-enabled (`crossorigin` attribute), otherwise its pixels cannot be read
(`video-unusable` error). For a webcam preview use `engine.stream` (`video.srcObject = engine.stream`) or pass your own
element: `engine.startWebcam({ video: myVideo })`. Camera choice: `listCameras()` (labels appear after permission),
then `startWebcam({ deviceId })`; or `{ facingMode: "environment" }`, `width`, `height`, `frameRate`
(defaults 1280 × 720 @ 30 fps, `"user"`).

## 8. Tracking modes

`"fullBody"` (default) · `"upperBody"` · `"handsOnly"`, switchable at runtime without restarting the camera:
`engine.setTrackingMode("handsOnly")`.

In V1 the mode decides **which perception runs**, not how tracking runs: Body Actions only in `fullBody`; hand gestures
in every mode. Pose and hand tracking run in all modes (pose improves left/right hand assignment), and `TrackingFrame`
is the same in all modes.

## 9. Configuration

```ts
createMotionEngine({
  assets: { baseUrl: "/motion-engine/" },
  trackingMode: "fullBody",
  modules: { bodyActions: true, handGestures: true },   // disable what you don't need: no model load, no inference
  bodyActions: { acceptance: "responsive" },             // or "conservative" (fewer, more certain events)
  handGestures: { acceptance: "responsive" },
  performance: { poseModel: "full", gpu: true },         // "lite": faster, less accurate
  advanced: false,                                        // raw prediction events (§12)
});
```

Model internals (windows, preprocessing, thresholds, cadence, MediaPipe settings) are deliberately not configurable:
changing them would invalidate the trained models.

## 10. Coordinates

- **`image`** — normalized coordinates of the **source video frame, unmirrored**: `x` → right, `y` → down, (0,0) =
  top-left, (1,1) = bottom-right (`frame.image` gives the pixel size). Points may lie slightly outside [0, 1].
  Map to the screen with `imageToElement(point, videoEl, { mirrored: true })` or `imageToViewport(point, { width,
  height, sourceWidth, sourceHeight, fit: "contain" | "cover" | "fill", mirrored })` — they handle letterboxing and
  cropping (centered `object-position`). Mirroring is a display choice only; the data is never mirrored.
- **`world`** — meters, right-handed: **+X = the subject's left**, +Y = up, **+Z = toward the camera**. Body points are
  relative to the pelvis. Hand points are placed in the same body space only when the body is visible
  (`hand.worldPlacement === "estimated"`), otherwise `null`; `hand.shape` (wrist-relative, meters) and `hand.palm`
  (orientation) are always measured. Depth comes from a single camera: good for relative motion, **not** metric depth.
- **`left` / `right`** always mean the **subject's anatomical side**, regardless of where it appears on screen.
- **`velocity`** — `image`: normalized units / s; `world`: m / s. Filtered; `null` until a point has been visible in two
  consecutive frames, reset when a hand track changes or after gaps.

## 11. Lifecycle and errors

`idle → loading → ready → starting → running ⇄ stopped`, plus `error` (recoverable: call `load()` / `start…()` again)
and `disposed` (terminal). `engine.on("state", …)`, `engine.getState()`, `engine.getModules()`.

```ts
await engine.stop();   // stops source + tracking, ends active actions/gestures; models stay loaded
engine.dispose();      // releases camera, workers, MediaPipe; required when you are done
```

Errors are `MotionEngineError` with a stable `code` and a `scope` (`"engine"`, `"bodyActions"`, `"handGestures"`):
`insecure-context`, `camera-unsupported`, `camera-permission-denied`, `camera-not-found`, `camera-busy`,
`camera-failed`, `video-not-ready`, `video-unusable`, `asset-load-failed`, `model-integrity-failed`,
`tracker-init-failed`, `tracking-failed`, `model-load-failed`, `inference-failed`, `invalid-option`, `invalid-state`,
`engine-disposed`. A failing model disables only its module; tracking and the other model keep running. Every
subscription returns an unsubscribe function; a throwing listener never stops the engine.

## 12. Advanced predictions

`createMotionEngine({ advanced: true })` adds raw model output: `bodyPrediction` (all 17 action probabilities per
inference, the accepted action, readiness, timings) and `handPrediction` (per-hand probability distributions over all 17
classes and the **experimental** two-hand `pair` hypothesis).

## 13. Requirements and limitations

- **Browsers:** a current Chromium, Firefox or Safari with WebAssembly and module Web Workers; WebGL 2 recommended.
  Verified in Chrome. Safari and Firefox are not yet verified (in particular the SDK-owned off-DOM `<video>`; pass your
  own element if needed).
- **Camera needs HTTPS** (or `http://localhost`).
- **Your app must serve the assets** (`copy-assets`); nothing is fetched from a third party.
- **Body Actions needs the full body in view** (head to ankles, stable for ~0.4 s) and works on a **~2 s sliding
  window**, so actions are recognized with up to ~2 s delay. Off outside `fullBody`.
- **Two-hand gestures** (hand_heart, take_picture, timeout) are experimental and raw-only in V1 (`advanced`): the model's
  two-hand hypothesis is unreliable on arbitrary two-hand poses.
- **Hand gestures are recognized from 2D landmarks:** some viewpoints are ambiguous. In particular a **fist** shown with
  the knuckles toward the camera or upward can occasionally be read as **point**; a fist seen from the side is clearer.
- **Hand landmarks have no per-landmark confidence** (the hand tracker does not provide one): `confidence` is 1 for a
  usable hand. Use `quality`.
- **3D is monocular:** world depth and hand placement are estimates (see §10).
- **handsOnly still runs pose** internally in V1.
- MediaPipe runs on the main thread (~25–40 ms per frame on a typical laptop).

## Optional debug overlay

```ts
import { drawTracking } from "motion-engine-sdk/debug";
engine.on("tracking", (f) => drawTracking(canvas.getContext("2d")!, f, { mirrored: true }));
```

## Example

`examples/vanilla` — webcam, preview, overlay, body action, hand gestures, fingertip position.

## Development

```bash
npm ci
npm run build          # stage assets (dist/assets) + build dist/
npm test               # unit, parity, architecture tests (Vitest)
npm run test:browser   # Playwright against examples/vanilla (Chrome, fake camera)
npm run typecheck && npm run lint
```

Maintainer notes: [`docs/internals.md`](docs/internals.md).

## License and credits

The SDK source code is released under the [MIT License](LICENSE).

The bundled ONNX models were trained on third-party datasets, and their use follows those datasets' terms:

- **Body Actions V1** was trained on [NTU RGB+D](https://rose1.ntu.edu.sg/dataset/actionRecognition/) (ROSE Lab,
  Nanyang Technological University), which is released for **non-commercial research use only**.
- **Hand Gestures V2** was trained on [HaGRID](https://github.com/hukenovs/hagrid) (CC BY-SA 4.0) plus our own recordings.

Because of this, **the bundled models are provided for non-commercial use**. If you need a commercial use, check the
dataset licenses or train your own models on data you are licensed to use.

Pose and hand landmarks come from [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0), and inference
uses [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT).
