import * as sdk from "motion-engine-sdk";
import { createMotionEngine, TRACKING_MODES, type TrackingMode } from "motion-engine-sdk";
import { drawTracking } from "motion-engine-sdk/debug";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const preview = $<HTMLVideoElement>("preview");
const overlay = $<HTMLCanvasElement>("overlay").getContext("2d")!;
const modeSelect = $<HTMLSelectElement>("mode");

// Assets were copied with `npx motion-engine-sdk copy-assets public/motion-engine` (default baseUrl "/motion-engine/").
const engine = createMotionEngine({ trackingMode: "upperBody" });

engine.on("state", (e) => ($("state").textContent = e.state));
engine.on("modules", (e) => ($("modules").textContent = `body ${e.modules.bodyActions} · hands ${e.modules.handGestures}`));
engine.on("error", (e) => ($("error").textContent = `${e.code}: ${e.message}`));
engine.on("bodyReadiness", (e) => ($("readiness").textContent = `${e.status}${e.missingRegions.length ? ` (missing ${e.missingRegions.join(", ")})` : ""}`));
engine.on("bodyActionStart", (e) => ($("body").textContent = `${e.action} (${Math.round(e.confidence * 100)}%)`));
engine.on("bodyActionEnd", () => ($("body").textContent = "–"));

const showHands = () => {
  const active = engine.getActiveHandGestures();
  $("hands").textContent = active.length ? active.map((g) => `${g.hand}: ${g.gesture}`).join(" · ") : "–";
};
engine.on("handGestureStart", showHands);
engine.on("handGestureEnd", showHands);

engine.on("tracking", (frame) => {
  drawTracking(overlay, frame, { mirrored: true });
  const tip = frame.hands.right?.joints.indexTip;
  $("tip").textContent = tip?.visible ? `x ${tip.image.x.toFixed(3)} · y ${tip.image.y.toFixed(3)}` : "–";
});

for (const mode of TRACKING_MODES) modeSelect.add(new Option(mode, mode, false, mode === engine.getTrackingMode()));
modeSelect.onchange = () => engine.setTrackingMode(modeSelect.value as TrackingMode);

$("start").onclick = async () => {
  await engine.startWebcam({ video: preview });
};
$("stop").onclick = async () => {
  await engine.stop();
  drawTracking(overlay, null);
};
addEventListener("pagehide", () => engine.dispose());

// Test harness handle (Playwright drives the SDK through it).
Object.assign(window, { motionEngineSdk: sdk, engine });
