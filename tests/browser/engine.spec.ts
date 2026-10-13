/**
 * Real browser (Chrome, fake camera) against the vanilla example harness: real MediaPipe, real ONNX Runtime Web
 * workers, assets installed by the copy-assets CLI and served at the default base URL /motion-engine/.
 */
import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

const json = (p: string) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
const bodyInput = json("../fixtures/body-actions/browser-input.json") as { cases: { features: string }[] };
const bodyLogits = json("../fixtures/body-actions/browser-logits.json") as { tolerance: number; cases: { caseIndex: number; logits: number[] }[] };
const handFeatures = json("../fixtures/hand-gestures/runtime-features.json") as { cases: { features: number[] }[] };
const handLogits = json("../fixtures/hand-gestures/golden-logits.json") as { tolerance: number; cases: { logits: number[] }[] };

type Sdk = typeof import("../../src/index");
type Win = { motionEngineSdk: Sdk; engine: import("../../src/index").MotionEngine };

async function open(page: Page) {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await page.waitForFunction(() => "motionEngineSdk" in window);
  return errors;
}

/** Runs a raw worker round trip exactly as the backends do (init with the model URL + hash, then one run). */
async function workerRun(page: Page, worker: "body" | "hand", init: Record<string, unknown>, run: Record<string, unknown>) {
  return page.evaluate(async ({ worker, init, run }) => {
    const base = new URL("/motion-engine/", location.href);
    const w = new Worker(new URL(`workers/${worker === "body" ? "body-action" : "hand-gesture"}.worker.mjs`, base), { type: "module" });
    const ask = (msg: Record<string, unknown>) => new Promise<Record<string, unknown>>((resolve, reject) => {
      w.onmessage = (e) => (e.data.error ? reject(new Error(e.data.error)) : resolve(e.data));
      w.onerror = (e) => reject(new Error(e.message));
      w.postMessage(msg);
    });
    try {
      const model = new URL(`models/${worker === "body" ? "body-actions-v1/body_action_lstm_v1" : "hand-gestures/hand_gesture_mlp_v2.1"}.onnx`, base).href;
      await ask({ ...init, kind: "init", id: 1, modelUrl: model });
      const input = run.b64 ? Uint8Array.from(atob(run.b64 as string), (c) => c.charCodeAt(0)) : new Float32Array(run.rows as number[]);
      const out = await ask({ kind: "run", id: 2, input: new Float32Array(input.buffer), batch: run.batch });
      return { logits: Array.from(out.logits as Float32Array), dims: out.dims as number[] };
    } finally { w.terminate(); }
  }, { worker, init, run });
}

test("both production ONNX workers reproduce the CPU reference logits from the copied assets", async ({ page }) => {
  await open(page);
  const bodyMeta = await (await page.request.get("/motion-engine/models/body-actions-v1/body_action_lstm_v1.metadata.json")).json();
  for (const c of bodyLogits.cases) {
    const out = await workerRun(page, "body", { modelHash: bodyMeta.modelHash }, { b64: bodyInput.cases[c.caseIndex].features });
    expect(out.dims).toEqual([1, 17]);
    expect(Math.max(...out.logits.map((v, i) => Math.abs(v - c.logits[i])))).toBeLessThanOrEqual(bodyLogits.tolerance);
  }
  const handMeta = await (await page.request.get("/motion-engine/models/hand-gestures/hand_gesture_mlp_v2.1.metadata.json")).json();
  const init = { modelSha256: handMeta.onnxSha256, inputName: "features", outputName: "logits", featureSize: 92, classCount: 17 };
  const rows = handFeatures.cases.map((c) => c.features);
  const out = await workerRun(page, "hand", init, { rows: rows.flat(), batch: rows.length });
  expect(out.dims).toEqual([rows.length, 17]);
  handLogits.cases.forEach((c, i) => {
    const got = out.logits.slice(i * 17, (i + 1) * 17);
    expect(Math.max(...got.map((v, k) => Math.abs(v - c.logits[k])))).toBeLessThanOrEqual(handLogits.tolerance);
  });
});

test("webcam: engine loads MediaPipe and BOTH models, runs, switches mode without restarting, stops and disposes", async ({ page }) => {
  const errors = await open(page);
  await page.getByRole("button", { name: "Start webcam" }).click();
  await expect(page.locator("#state")).toHaveText("running", { timeout: 60_000 });
  const probe = () => page.evaluate(() => {
    const { engine } = window as unknown as Win;
    return { state: engine.getState(), modules: engine.getModules(), frame: engine.getLatestFrame(), source: engine.getSource(), stream: !!engine.stream };
  });
  await expect.poll(async () => (await probe()).frame?.frameIndex ?? -1, { timeout: 30_000 }).toBeGreaterThan(10);
  const a = await probe();
  // upperBody mode (example default): Body loaded but inactive, Hands ready
  expect(a.modules).toEqual({ bodyActions: "inactive", handGestures: "ready" });
  expect(a.source).toMatchObject({ kind: "webcam" });
  expect(a.stream).toBe(true);
  expect(a.frame).toMatchObject({ image: { width: expect.any(Number), height: expect.any(Number) } });
  await page.getByLabel("Tracking mode").selectOption("fullBody");
  await expect.poll(async () => (await probe()).modules.bodyActions).toBe("ready");
  const sessionBefore = a.frame!.sessionId;
  const frameBefore = (await probe()).frame!.frameIndex;
  await expect.poll(async () => (await probe()).frame!.frameIndex, { timeout: 10_000 }).toBeGreaterThan(frameBefore + 5);
  expect((await probe()).frame!.sessionId).toBe(sessionBefore); // the camera/session was never restarted
  await page.getByRole("button", { name: "Stop" }).click();
  await expect(page.locator("#state")).toHaveText("stopped");
  expect((await probe()).frame).toBeNull();
  const disposed = await page.evaluate(() => { const { engine } = window as unknown as Win; engine.dispose(); return engine.getState(); });
  expect(disposed).toBe("disposed");
  expect(await page.locator("#error").textContent()).toBe("–");
  expect(errors).toEqual([]);
});

test("external video source: a consumer-owned <video> (canvas capture stream) is tracked", async ({ page }) => {
  await open(page);
  const result = await page.evaluate(async () => {
    const { motionEngineSdk } = window as unknown as Win;
    const canvas = document.createElement("canvas");
    canvas.width = 640; canvas.height = 360;
    const ctx = canvas.getContext("2d")!;
    let t = 0;
    const paint = setInterval(() => { ctx.fillStyle = `hsl(${(t += 7) % 360} 60% 50%)`; ctx.fillRect(0, 0, 640, 360); }, 30);
    const video = document.createElement("video");
    video.muted = true; video.playsInline = true;
    video.srcObject = canvas.captureStream(30);
    await video.play();
    const engine = motionEngineSdk.createMotionEngine({ modules: { bodyActions: false } });
    const frames: number[] = [];
    engine.on("tracking", (f) => frames.push(f.frameIndex));
    const source = await engine.startVideo(video);
    await new Promise((r) => setTimeout(r, 2500));
    const modules = engine.getModules();
    engine.dispose();
    clearInterval(paint);
    return { source, frames: frames.length, modules };
  });
  expect(result.source).toMatchObject({ kind: "video", width: 640, height: 360 });
  expect(result.frames).toBeGreaterThan(10);
  expect(result.modules).toEqual({ bodyActions: "disabled", handGestures: "ready" });
});

test("a wrong asset base URL fails clearly with an SDK error (no crash)", async ({ page }) => {
  await open(page);
  const err = await page.evaluate(async () => {
    const { motionEngineSdk } = window as unknown as Win;
    const engine = motionEngineSdk.createMotionEngine({ assets: { baseUrl: "/nowhere/" } });
    try { await engine.load(); return null; } catch (e) { const x = e as { code: string; name: string }; return { code: x.code, name: x.name, state: engine.getState() }; }
  });
  expect(err).toMatchObject({ name: "MotionEngineError", state: "error" });
  expect(["asset-load-failed", "tracker-init-failed"]).toContain(err!.code);
});

test("startWebcam() without a <video>: the SDK-owned (detached) element is tracked and the stream is exposed", async ({ page }) => {
  await open(page);
  const result = await page.evaluate(async () => {
    const { motionEngineSdk } = window as unknown as Win;
    const engine = motionEngineSdk.createMotionEngine({ modules: { bodyActions: false, handGestures: false } });
    let frames = 0;
    engine.on("tracking", () => frames++);
    const source = await engine.startWebcam();
    await new Promise((r) => setTimeout(r, 2500));
    const detached = engine.video !== null && !engine.video.isConnected;
    const out = { source, frames, detached, stream: engine.stream instanceof MediaStream, state: engine.getState() };
    engine.dispose();
    return out;
  });
  expect(result.state).toBe("running");
  expect(result.detached).toBe(true);
  expect(result.stream).toBe(true);
  expect(result.source).toMatchObject({ kind: "webcam" });
  expect(result.frames).toBeGreaterThan(10);
});
