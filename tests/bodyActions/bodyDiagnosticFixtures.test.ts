/**
 * Committed Body diagnostic recordings made by the real runtime + recorder + production ONNX graph (onnxruntime-web
 * under Node) from SYNTHETIC deterministic streams. They exercise the export → offline reproduction path
 * (TS here, Python in research/body-actions/training/test_body_recording.py). They are pipeline fixtures, NOT evidence about
 * live model quality.
 *
 * Regenerate: WRITE_BODY_RECORDING_FIXTURES=1 npx vitest run tests/bodyActions/bodyDiagnosticFixtures.test.ts
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { BODY_ACTION_SPEC } from "@/perception/bodyActions/model/contract";
import { encodeBodyActionInput } from "@/perception/bodyActions/model/features";
import { fnv1aFloat32 } from "@/perception/bodyActions/diagnostics/tensorHash";
import { buildBodyWindow } from "@/perception/windows";
import { expandBodyFrame, parseBodyRecording } from "@/perception/bodyActions/diagnostics/recording";
import { bodyStream, type BodyStreamOptions } from "../fixtures/bodyStream";
import { BODY_METADATA, simulate } from "./bodySimulation";
import { NodeOnnxBodyBackend } from "./nodeOnnxBodyBackend";

const DIR = "tests/fixtures/body-actions/recordings";
const FIXTURES: { label: string; stream: BodyStreamOptions; inferred: boolean }[] = [
  { label: "idle_standing", stream: { seed: 21, durationMs: 3600, flickeringLegs: false }, inferred: true },
  // Upper body only: hips + legs invalid → the readiness gate blocks every window (never reaches ONNX).
  { label: "idle_partial_body", stream: { seed: 23, durationMs: 3600, legConfidence: 0, hipConfidence: 0 }, inferred: false },
  { label: "wave", stream: { seed: 22, durationMs: 3600, wave: true, flickeringLegs: false }, inferred: true },
];
const path = (label: string) => `${DIR}/${label}.json`;

describe("Body diagnostic recording fixtures", () => {
  for (const f of FIXTURES) it(`${f.label}: every window reproduces from the exported frames (TS) and its logits from ONNX`, async () => {
    if (process.env.WRITE_BODY_RECORDING_FIXTURES) {
      mkdirSync(DIR, { recursive: true });
      const { recording } = await simulate(bodyStream({ ...f.stream, sessionId: `fixture-${f.label}` }), { record: f.label, backend: new NodeOnnxBodyBackend() });
      writeFileSync(path(f.label), JSON.stringify({ ...recording!, createdAt: "2026-10-06T00:00:00.000Z" }) + "\n");
    }
    expect(existsSync(path(f.label))).toBe(true);
    const rec = parseBodyRecording(JSON.parse(readFileSync(path(f.label), "utf8")));
    expect(rec.model?.modelHash).toBe(BODY_METADATA.modelHash);
    expect(rec).toMatchObject({ version: 3, trackingMode: "fullBody" });
    const inferred = rec.windows.filter(w => w.status === "inferred");
    if (f.inferred) expect(inferred.length).toBeGreaterThan(10);
    else {
      expect(inferred).toHaveLength(0);
      expect(rec.windows.length).toBeGreaterThan(10);
      expect(rec.windows.every(w => w.status === "blocked_not_ready" && !w.gate.allowed && w.gate.missingRegions.includes("hips") && !w.gate.rootValid)).toBe(true);
    }
    // Every encoded window (submitted or blocked) reproduces its fingerprint.
    for (const w of rec.windows.filter(x => x.tensorHash)) {
      const frames = rec.sessions[0].frames.filter(x => x.t <= w.cutoffMs).map(x => expandBodyFrame(x, rec.sessions[0].sessionId));
      const input = encodeBodyActionInput(buildBodyWindow(frames, rec.sessions[0].anchorMs, w.id.endGridIndex, BODY_ACTION_SPEC)!.tensors, BODY_METADATA.inputEncoding.standardization);
      expect(fnv1aFloat32(input)).toBe(w.tensorHash);
    }
    const backend = new NodeOnnxBodyBackend();
    await backend.initialize();
    const s = rec.sessions[0];
    for (const w of inferred) {
      const frames = s.frames.filter(x => x.t <= w.cutoffMs).map(x => expandBodyFrame(x, s.sessionId));
      const input = encodeBodyActionInput(buildBodyWindow(frames, s.anchorMs, w.id.endGridIndex, BODY_ACTION_SPEC)!.tensors, BODY_METADATA.inputEncoding.standardization);
      expect(fnv1aFloat32(input)).toBe(w.tensorHash);
      const { logits } = await backend.run(input);
      expect(Array.from(logits)).toEqual(w.logits); // same WASM graph, same input → identical logits
    }
  }, 120_000);

  it("legacy v2 recordings (captureMode naming) are upgraded on read, losslessly", () => {
    const v3 = parseBodyRecording(JSON.parse(readFileSync(path("idle_partial_body"), "utf8")));
    const { trackingMode, trackingModeChanges, ...rest } = structuredClone(v3);
    const v2 = { ...rest, version: 2, captureMode: trackingMode, captureModeChanges: trackingModeChanges,
      windows: v3.windows.map(({ gate: { trackingMode: m, ...gate }, ...w }) => ({ ...w, gate: { ...gate, captureMode: m } })) };
    expect(JSON.stringify(v2)).not.toMatch(/trackingMode/);
    expect(parseBodyRecording(JSON.parse(JSON.stringify(v2)))).toEqual(v3);
  });
});
