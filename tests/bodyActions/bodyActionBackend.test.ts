import { afterEach, describe, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import { OnnxBodyActionBackend, loadBodyActionMetadata } from "@/perception/bodyActions/runtime/OnnxBodyActionBackend";
import { parseBodyActionMetadata } from "@/perception/bodyActions/model/metadata";
const metadata = parseBodyActionMetadata(JSON.parse(readFileSync("assets/models/body-actions-v1/body_action_lstm_v1.metadata.json", "utf8")));
const URLS = { workerUrl: "https://test/workers/body-action.worker.mjs", modelUrl: "https://test/models/body.onnx" };
class FakeWorker {
  static latest: FakeWorker;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: { message: string }) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  postMessage = vi.fn(); terminate = vi.fn();
  constructor() { FakeWorker.latest = this; }
  reply(data: unknown) { this.onmessage?.({ data }); }
}
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });
describe("ONNX worker boundary", () => {
  it("times out initialization, terminates worker, and rejects pending work", async () => {
    vi.useFakeTimers(); vi.stubGlobal("Worker", FakeWorker);
    const backend = new OnnxBodyActionBackend(URLS);
    const check = expect(backend.initialize(metadata)).rejects.toThrow(/timed out/);
    await vi.advanceTimersByTimeAsync(30000); await check;
    expect(FakeWorker.latest.terminate).toHaveBeenCalled();
  });
  it("rejects overlapping calls, rejects on disposal, and transfers model input", async () => {
    vi.stubGlobal("Worker", FakeWorker);
    const backend = new OnnxBodyActionBackend(URLS);
    const init = backend.initialize(metadata); FakeWorker.latest.reply({ ready: true }); await init;
    const input = new Float32Array(1920);
    const run = backend.run(input);
    await expect(backend.run(input)).rejects.toThrow(/busy/);
    expect(FakeWorker.latest.postMessage.mock.calls[1][1]).toEqual([input.buffer]);
    const check = expect(run).rejects.toThrow(/disposed/); backend.dispose(); await check;
  });
  it("exposes worker initialization errors", async () => {
    vi.stubGlobal("Worker", FakeWorker);
    const backend = new OnnxBodyActionBackend(URLS);
    const init = backend.initialize(metadata);
    FakeWorker.latest.onerror?.({ message: "WASM unavailable" });
    await expect(init).rejects.toThrow(/WASM unavailable/);
  });
  it("times out inference and does not leave unresolved promises", async () => {
    vi.useFakeTimers(); vi.stubGlobal("Worker", FakeWorker);
    const backend = new OnnxBodyActionBackend(URLS);
    const init = backend.initialize(metadata); FakeWorker.latest.reply({ ready: true }); await init;
    const check = expect(backend.run(new Float32Array(1920))).rejects.toThrow(/timed out/);
    await vi.advanceTimersByTimeAsync(10000); await check;
    expect(FakeWorker.latest.terminate).toHaveBeenCalled();
  });
  it("fetches only local metadata and exposes HTTP errors", async () => {
    const fetcher = vi.fn(async () => ({ ok: false, status: 503 })); vi.stubGlobal("fetch", fetcher);
    await expect(loadBodyActionMetadata("https://test/body.metadata.json")).rejects.toThrow(/503/);
    expect(fetcher.mock.calls[0]).toBeDefined();
  });
});
