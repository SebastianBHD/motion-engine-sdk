import { test, expect, type Page } from "@playwright/test";
import fixture from "../fixtures/body-actions/browser-input.json";
import expectedOutputs from "../fixtures/body-actions/browser-logits.json";
import { MotionPipeline } from "../../src/motion/MotionPipeline";
import { rawBody, rawFrame } from "../fixtures/raw";
import type { MotionStore } from "../../src/runtime/MotionStore";
import type { ActionSnapshot } from "../../src/perception/bodyActions/runtime/BodyActionRuntime";
import type { HandGestureSnapshot } from "../../src/perception/handGestures/runtime/HandGestureRuntime";
import type { ConsoleSnapshot } from "../../src/ui/console/ConsoleStore";

for (const expected of expectedOutputs.cases) test(`real WASM worker matches Python CPU: ${expected.name}`, async ({ page }) => {
  await page.goto("/");
  const result = await page.evaluate(async ({ features }) => {
    const metadata = await (await fetch("/models/body-actions-v1/body_action_lstm_v1.metadata.json")).json();
    const worker = new Worker("/body-action.worker.mjs", { type: "module" });
    const request = (message: unknown): Promise<{ ready?: boolean; logits: Float32Array; dims: number[]; latencyMs: number; error?: string }> => new Promise((resolve, reject) => {
      worker.onmessage = e => e.data.error ? reject(new Error(e.data.error)) : resolve(e.data);
      worker.onerror = e => reject(new Error(e.message));
      worker.postMessage(message);
    });
    try {
      await request({ kind: "init", modelHash: metadata.modelHash });
      const bytes = Uint8Array.from(atob(features), x => x.charCodeAt(0));
      const actual = await request({ kind: "run", input: new Float32Array(bytes.buffer) });
      return { dims: actual.dims, logits: Array.from(actual.logits), latencyMs: actual.latencyMs };
    } finally { worker.terminate(); }
  }, { features: fixture.cases[expected.caseIndex].features });
  expect(result.dims).toEqual([1, 17]);
  expect(result.logits).toHaveLength(17);
  expect(result.logits.every(Number.isFinite)).toBe(true);
  expect(result.latencyMs).toBeGreaterThan(0);
  const maxDiff = Math.max(...result.logits.map((value, i) => Math.abs(value - expected.logits[i])));
  expect(maxDiff).toBeLessThanOrEqual(expectedOutputs.tolerance);
  console.log(`Actual browser WASM inference: ${result.latencyMs.toFixed(2)} ms, max CPU difference ${maxDiff}`);
});


// ------------------------------------------------------------------------------------------------ helpers
type Win = { __motionStore: MotionStore; __runtime: { actions: { getSnapshot(): ActionSnapshot }; handGestures: { getSnapshot(): HandGestureSnapshot }; console: { getSnapshot(): ConsoleSnapshot } } };
type Frame = ReturnType<typeof frames>[number];
function frames(start: number, count: number, sessionId: string, mutate?: (body: ReturnType<typeof rawBody>, i: number) => void, pipeline = new MotionPipeline()) {
  return Array.from({ length: count }, (_, i) => {
    const body = rawBody();
    mutate?.(body, i);
    const raw = rawFrame((start + i) * 1000 / 30, { body, sessionId });
    return { raw, ...pipeline.step(raw) };
  });
}
const publish = (page: Page, fs: Frame[]) => page.evaluate(fs => {
  const store = (window as unknown as Win).__motionStore;
  fs.forEach(({ frame, raw, observation }) => store.publish(frame, raw, observation));
}, fs);
/** Body runtime snapshot via the dev-only handle (installed by an effect after hydration; null until then). */
const body = async (page: Page) => (await page.evaluate(() => (window as unknown as Partial<Win>).__runtime?.actions.getSnapshot() ?? null))!;
async function ready(page: Page) {
  await page.goto("/");
  await expect.poll(async () => (await body(page))?.modelStatus, { timeout: 30_000 }).toBe("ready");
}
const liveStrip = (page: Page) => page.getByRole("region", { name: "Live predictions" });
const bodyCard = (page: Page) => liveStrip(page).getByRole("region", { name: "Body", exact: true });
const sheet = (page: Page, name: string) => page.getByRole("dialog", { name });

// ------------------------------------------------------------------------------------------------ main page
test("main page: Body raw + accepted on the live strip; Settings drive the acceptance policy; raw survives a dropout, clears on absence", async ({ page }) => {
  await ready(page);
  await expect(page.getByRole("dialog")).toHaveCount(0); // no sheet open by default: no diagnostic wall
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  const settings = sheet(page, "Settings");
  for (const name of ["Retain confidence", "Enter confidence", "Consecutive predictions"]) await settings.getByLabel(name).press("Home");
  await expect.poll(async () => (await body(page)).settings).toMatchObject({ retainConfidence: 0, enterConfidence: 0, confirmationCount: 1 }); // same runtime state as before
  await settings.getByRole("button", { name: "Close Settings" }).click();
  await expect(settings).toHaveCount(0);
  const pipeline = new MotionPipeline();
  await publish(page, frames(0, 61, "replay", undefined, pipeline));
  await expect(bodyCard(page)).toContainText("accepted:");
  await expect(bodyCard(page)).not.toContainText("accepted: none");
  await expect.poll(async () => (await body(page)).decision.detected?.label ?? null).not.toBeNull();
  const raw = (await body(page)).raw!.ranked[0];
  await expect(bodyCard(page)).toContainText(raw.label, { ignoreCase: true });
  await expect(bodyCard(page)).toContainText("READY");
  await page.screenshot({ path: "test-results/main-live.png" });
  // One missing-body frame never clears RAW at once; without further observations it is cleared explicitly.
  await publish(page, frames(63, 1, "replay", b => { for (const k of Object.keys(b.keypoints)) b.keypoints[k as keyof typeof b.keypoints].confidence = 0; }, pipeline));
  await expect(bodyCard(page)).toContainText(/cleared: (body unavailable|tracking stale)/, { timeout: 5_000 });
  expect((await body(page)).decision.detected).toBeNull();
  await page.getByRole("button", { name: "Start camera", exact: true }).click();
  await expect(page.getByRole("button", { name: "Stop camera", exact: true })).toBeVisible({ timeout: 30_000 });
  await page.getByRole("button", { name: "Stop camera", exact: true }).click();
});

test("probability panel: All shows the four distributions; tabs enlarge one; bars update live", async ({ page }) => {
  await ready(page);
  const panel = page.getByRole("region", { name: "Live model probabilities" });
  for (const n of ["Body", "Hand A", "Hand B", "Pair hypothesis"]) await expect(panel.getByRole("region", { name: `${n} probabilities` })).toBeVisible();
  await expect(panel.getByRole("listitem")).toHaveCount(68);
  await publish(page, frames(0, 61, "bars"));
  const bodyDist = panel.getByRole("region", { name: "Body probabilities" });
  await expect(bodyDist.locator(".prob-row.top1")).toHaveCount(1);
  const raw = (await body(page)).raw!.ranked[0];
  await expect(bodyDist.locator(".prob-row.top1")).toContainText(raw.label);
  await panel.getByRole("tab", { name: "Pair" }).click();
  await expect(panel.getByRole("region", { name: "Pair hypothesis probabilities" })).toContainText("not routed");
  await expect(panel.getByRole("region", { name: "Body probabilities" })).toHaveCount(0);
  await panel.getByRole("tab", { name: "Body" }).click();
  await expect(panel.getByRole("listitem")).toHaveCount(17);
  await panel.screenshot({ path: "test-results/probabilities-body.png" });
});

// ------------------------------------------------------------------------------------------------ console
test("developer console: structured rows, filters, pause/resume, clear, expandable details; supersedes Prediction History", async ({ page }) => {
  await ready(page);
  await page.getByRole("button", { name: "Console", exact: true }).click();
  const con = sheet(page, "Developer console");
  await expect(con).toBeVisible();
  await con.getByLabel("Verbose").check();
  const pipeline = new MotionPipeline();
  let next = 0;
  const feed = async (n: number) => { await publish(page, frames(next, n, "console", undefined, pipeline)); next += n; };
  const bodyRows = con.getByRole("listitem").filter({ hasText: "PREDICTION" }).filter({ hasText: "BODY" });
  await feed(61);
  await expect(bodyRows).toHaveCount(1);
  await feed(9);
  await expect(bodyRows).toHaveCount(2);
  // Pause: inference continues, the console records nothing.
  await con.getByRole("button", { name: /Pause/ }).click();
  await feed(9);
  await expect.poll(async () => (await body(page)).completed).toBe(3);
  await expect(bodyRows).toHaveCount(2);
  await expect(con).toContainText("PAUSED");
  await con.getByRole("button", { name: /Resume/ }).click();
  // Filters: hide BODY, show again; text filter.
  const sources = con.getByRole("group", { name: "Sources" });
  await sources.getByRole("button", { name: "body" }).click();
  await expect(bodyRows).toHaveCount(0);
  await sources.getByRole("button", { name: "body" }).click();
  await expect(bodyRows).toHaveCount(2);
  await con.getByLabel("Filter console text").fill("raw:");
  await expect(con.getByRole("listitem")).toHaveCount(2);
  await con.getByLabel("Filter console text").fill("");
  // Expand a prediction row: the old Prediction History detail (top-5, decision, exact model input).
  await bodyRows.first().getByRole("button").click();
  await expect(bodyRows.first()).toContainText("below_enter_threshold");
  await expect(bodyRows.first()).toContainText("Enter threshold".toLowerCase());
  await bodyRows.first().getByText("Model input (exact window)").click();
  await expect(bodyRows.first().getByRole("table", { name: "Left leg", exact: true }).locator("tbody tr").first()).toContainText("30/30");
  await page.screenshot({ path: "test-results/console.png" });
  // Clear, then new events arrive again.
  await con.getByRole("button", { name: "Clear", exact: true }).click();
  await expect(con.getByRole("listitem")).toHaveCount(0);
  await feed(9);
  await expect(bodyRows).toHaveCount(1);
  // Hide the console: inference keeps running.
  await con.getByRole("button", { name: "Close Developer console" }).click();
  await expect(con).toHaveCount(0);
  await feed(9);
  await expect.poll(async () => (await body(page)).completed).toBe(5);
});

test("bounded console history (capacity) in the live app", async ({ page }) => {
  await ready(page);
  const cap = await page.evaluate(() => (window as unknown as Win).__runtime.console.getSnapshot().capacity);
  expect(cap).toBe(1000);
});

// ------------------------------------------------------------------------------------------------ diagnostics + recorder
test("diagnostic recorder lives in Diagnostics → Recorder; a recording survives closing the sheet; ML-only download", async ({ page }) => {
  await ready(page);
  await page.getByRole("button", { name: "Diagnostics", exact: true }).click();
  const diag = sheet(page, "Advanced diagnostics");
  await diag.getByRole("tab", { name: "Recorder" }).click();
  const recorder = diag.getByLabel("Body diagnostic recorder");
  await recorder.getByLabel("Label").selectOption("idle_standing");
  await recorder.getByRole("button", { name: /Record/ }).click();
  await expect(recorder).toContainText("RECORDING “idle_standing”");
  await diag.getByRole("button", { name: "Close Advanced diagnostics" }).click();
  const pipeline = new MotionPipeline();
  const all = frames(0, 75, "recorder-smoke", undefined, pipeline);
  for (let i = 0; i < all.length; i += 5) { await publish(page, all.slice(i, i + 5)); await page.waitForTimeout(40); }
  await page.getByRole("button", { name: "Diagnostics", exact: true }).click();
  await expect(recorder).toContainText(/inferred [1-9]/);
  await recorder.getByRole("button", { name: /Stop/ }).click();
  const [download] = await Promise.all([page.waitForEvent("download"), recorder.getByRole("button", { name: /Download/ }).click()]);
  expect(download.suggestedFilename()).toMatch(/^body-diag_idle_standing_.*\.json$/);
  const rec = JSON.parse(await (await download.createReadStream()).toArray().then(chunks => Buffer.concat(chunks).toString("utf8")));
  expect(rec).toMatchObject({ format: "motion-puppet/body-diagnostic-recording", version: 3, label: "idle_standing", labelGroup: "negative", trackingMode: "fullBody" });
  expect(rec.sessions[0].frames).toHaveLength(75);
  const inferred = rec.windows.filter((w: { status: string }) => w.status === "inferred");
  expect(inferred.length).toBeGreaterThan(0);
  expect(inferred[0].logits).toHaveLength(17);
  expect(JSON.stringify(rec)).not.toMatch(/data:image|video/i);
});

test("readiness: compact summary on the Body card, per-joint detail in Diagnostics; modes via the single Settings selector", async ({ page }) => {
  await ready(page);
  const pipeline = new MotionPipeline();
  await publish(page, frames(0, 90, "readiness", b => { for (const k of ["leftAnkle", "rightAnkle"] as const) { b.keypoints[k].confidence = 0; b.keypoints[k].image.y = 1.2; } }, pipeline));
  const card = bodyCard(page);
  await expect(card).toContainText("WAITING");
  await expect(card).toContainText("NOT READY");
  await expect(card).toContainText("Missing: ankles");
  await expect(card).toContainText("Move back until your feet are visible.");
  expect((await body(page)).completed).toBe(0); // partial body never reaches the model
  await card.getByRole("button", { name: "Body readiness details" }).click();
  const diag = sheet(page, "Advanced diagnostics");
  await expect(diag.getByRole("tab", { name: "Body model" })).toHaveAttribute("aria-selected", "true");
  await expect(diag.getByLabel("Body readiness")).toContainText("left ankle (outside image)");
  await diag.screenshot({ path: "test-results/diagnostics-body.png" });
  await diag.getByRole("button", { name: "Close Advanced diagnostics" }).click();
  await publish(page, frames(90, 75, "readiness", undefined, pipeline));
  await expect.poll(async () => (await body(page)).completed).toBeGreaterThan(0);
  await expect(card).toContainText("%");
  // Modes from the ONE selector (Settings → Tracking Mode).
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  const mode = sheet(page, "Settings").getByLabel("Tracking Mode");
  await mode.selectOption("upperBody");
  await expect(liveStrip(page)).toContainText("Upper Body", { ignoreCase: true });
  await expect(card).toContainText("Full Body required");
  expect((await body(page)).decision.detected).toBeNull();
  await mode.selectOption("handsOnly");
  await expect(liveStrip(page)).toContainText("Hands Only", { ignoreCase: true });
  await expect(card).toContainText("OFF");
  await mode.selectOption("fullBody");
  await expect(card).toContainText(/ACQUIRING|NOT READY|WAITING/);
});

// ------------------------------------------------------------------------------------------------ single source of truth + no restarts
test("one Tracking Mode selector; opening/closing every panel never restarts the camera or inference", async ({ page }) => {
  await ready(page);
  await expect(page.getByLabel("Tracking Mode")).toHaveCount(0); // only inside Settings
  await expect(page.getByRole("group", { name: /capture mode/i })).toHaveCount(0);
  await expect(page.getByText(/Focus \(camera/)).toHaveCount(0);
  await page.getByRole("button", { name: "Start camera", exact: true }).click();
  await expect(page.getByRole("button", { name: "Stop camera", exact: true })).toBeVisible({ timeout: 30_000 });
  const probe = () => page.evaluate(() => {
    const w = window as unknown as Win;
    return { session: w.__motionStore.raw?.sessionId ?? null, version: w.__motionStore.version, ticks: w.__runtime.actions.getSnapshot().counters.schedulerTicks, body: w.__runtime.actions.getSnapshot().modelStatus, hands: w.__runtime.handGestures.getSnapshot().modelStatus };
  });
  await expect.poll(async () => (await probe()).version, { timeout: 30_000 }).toBeGreaterThan(5);
  const before = await probe();
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  await expect(page.getByLabel("Tracking Mode")).toHaveCount(1);
  const select = sheet(page, "Settings").getByLabel("Tracking Mode");
  for (const m of ["upperBody", "handsOnly", "fullBody"] as const) {
    await select.selectOption(m);
    await expect(page.locator(".viewport")).toHaveAttribute("data-tracking-mode", m);
  }
  await page.keyboard.press("Escape");
  await expect(sheet(page, "Settings")).toHaveCount(0);
  await page.getByRole("button", { name: "Console", exact: true }).click();
  await page.getByRole("button", { name: "Diagnostics", exact: true }).click();
  for (const t of ["Overview", "Tracking", "Body model", "Hand model", "ML foundation", "Recorder"]) {
    await sheet(page, "Advanced diagnostics").getByRole("tab", { name: t }).click();
    await page.waitForTimeout(200);
  }
  await page.screenshot({ path: "test-results/diagnostics-with-console.png" });
  await page.getByRole("button", { name: "Close Advanced diagnostics" }).click();
  await page.getByRole("button", { name: "Close Developer console" }).click();
  const after = await probe();
  expect(after.session).toBe(before.session);          // camera/tracking session never restarted
  expect(after.version).toBeGreaterThan(before.version); // frames kept flowing
  expect(after.ticks).toBeGreaterThan(before.ticks);     // Body scheduler kept running, never reset
  expect(after).toMatchObject({ body: "ready", hands: "ready" }); // no model re-initialization
  await page.getByRole("button", { name: "Stop camera", exact: true }).click();
});

for (const artifact of ["body_action_lstm_v1.metadata.json", "body_action_lstm_v1.onnx"]) {
  test(`${artifact} fetch failure is visible and camera still works`, async ({ page }) => {
    await page.route(`**/${artifact}`, route => route.fulfill({ status: 503, body: "unavailable" }));
    await page.goto("/");
    await expect(bodyCard(page)).toContainText("MODEL ERROR", { timeout: 30_000 });
    await expect(bodyCard(page)).toContainText("503");
    await page.getByRole("button", { name: "Start camera", exact: true }).click();
    await expect(page.getByRole("button", { name: "Stop camera", exact: true })).toBeVisible({ timeout: 30_000 });
    await page.getByRole("button", { name: "Stop camera", exact: true }).click();
    await page.unroute(`**/${artifact}`);
    await bodyCard(page).getByRole("button", { name: "Body readiness details" }).click();
    const diag = sheet(page, "Advanced diagnostics");
    await diag.getByRole("button", { name: "Load / retry Body model" }).click();
    await expect.poll(async () => (await body(page)).modelStatus, { timeout: 30_000 }).toBe("ready");
    await expect(bodyCard(page)).not.toContainText("MODEL ERROR");
  });
}
