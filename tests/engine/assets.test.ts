import { execFileSync, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { ASSET_PATHS, DEFAULT_ASSET_BASE_URL, resolveAssetUrls } from "@/engine/assets";

const ROOT = path.join(__dirname, "../..");
const STAGED = path.join(ROOT, "dist/assets");
const CLI = path.join(ROOT, "bin/motion-engine-sdk.mjs");
const sha256 = (file: string) => createHash("sha256").update(readFileSync(file)).digest("hex");

beforeAll(() => {
  // The staged directory is a build product; build it if a fresh checkout has not yet.
  if (!existsSync(path.join(STAGED, "manifest.json"))) execFileSync(process.execPath, [path.join(ROOT, "scripts/stage-assets.mjs")], { cwd: ROOT });
}, 300_000);

describe("asset URL resolution", () => {
  it("default base /motion-engine/ resolves against the document", () => {
    const u = resolveAssetUrls(undefined, "https://app.test/some/page.html");
    expect(DEFAULT_ASSET_BASE_URL).toBe("/motion-engine/");
    expect(u.bodyModel).toBe("https://app.test/motion-engine/models/body-actions-v1/body_action_lstm_v1.onnx");
    expect(u.mediapipeWasm).toBe("https://app.test/motion-engine/mediapipe/wasm");
    expect(u.handWorker).toBe("https://app.test/motion-engine/workers/hand-gesture.worker.mjs");
  });
  it("relative, absolute and slash-less base URLs", () => {
    expect(resolveAssetUrls("static/me", "https://app.test/a/b.html").poseModel.lite).toBe("https://app.test/a/static/me/mediapipe/models/pose_landmarker_lite.task");
    expect(resolveAssetUrls("https://cdn.test/x/").handModel).toBe("https://cdn.test/x/models/hand-gestures/hand_gesture_mlp_v2.1.onnx");
    expect(() => resolveAssetUrls("/relative-without-document")).toThrow(TypeError);
    expect(() => resolveAssetUrls("")).toThrow(TypeError);
  });
});

describe("staged assets (dist/assets)", () => {
  const manifest = () => JSON.parse(readFileSync(path.join(STAGED, "manifest.json"), "utf8")) as { files: { path: string; bytes: number; sha256: string }[] };
  const required = [
    ASSET_PATHS.poseModel.full, ASSET_PATHS.poseModel.lite, ASSET_PATHS.handLandmarker, ASSET_PATHS.bodyWorker, ASSET_PATHS.bodyModel,
    ASSET_PATHS.bodyMetadata, ASSET_PATHS.handWorker, ASSET_PATHS.handModel, ASSET_PATHS.handMetadata,
    "mediapipe/wasm/vision_wasm_internal.wasm", "onnxruntime/ort.wasm.min.mjs", "onnxruntime/ort-wasm-simd-threaded.wasm",
  ];
  it("contain every path the engine and the workers request, and nothing outside the layout", () => {
    const paths = manifest().files.map((f) => f.path);
    for (const p of required) expect(paths, p).toContain(p);
    expect(paths.every((p) => /^(mediapipe\/(wasm|models)|onnxruntime|models\/(body-actions-v1|hand-gestures)|workers)\//.test(p))).toBe(true);
    expect(paths.some((p) => /character|\.glb|\.vrm|research|\.npz/i.test(p))).toBe(false);
  });
  it("ship the production models byte-identical, and the manifest matches the files", () => {
    for (const f of manifest().files) expect(sha256(path.join(STAGED, f.path)), f.path).toBe(f.sha256);
    expect(sha256(path.join(STAGED, ASSET_PATHS.bodyModel))).toBe("179fba8015c9d6fef20c8e028160ab81428b33f04445d9eca365d7badf82a697");
    expect(sha256(path.join(STAGED, ASSET_PATHS.bodyMetadata))).toBe("56a3843790d6c53604a1e49470d9c59df55fc5bdba6c42abb01016b22fd1152e");
    expect(sha256(path.join(STAGED, ASSET_PATHS.handModel))).toBe("ad9ddcb47d46764ace8e5a147c9951a4b85a7f0ccb8259f40e4408ffc6ca1416");
    expect(sha256(path.join(STAGED, ASSET_PATHS.handMetadata))).toBe("5ea712ee122ea8969b0f0638d1c0c2306af1d580f368e2515aee8a0bc44ffb16");
  });
  it("ship exactly one hand model: the live-approved PALM A2 (2.1.0), never a previous hand model", () => {
    const APPROVED = "ad9ddcb47d46764ace8e5a147c9951a4b85a7f0ccb8259f40e4408ffc6ca1416"; // Hand V2 PALM cycle A2-FINAL
    const RETIRED = {
      "2.0.0 (Stage 1 A1-FINAL)": "872b94fe66c85f13c78078ecedf5b3e8f504391714c6b08e6b0df767ff8f9802",
      "1.0.0 (Hand Gestures V1)": "fbf42b4b3e4a2f9c9da559b01d5e273028a5e2a70f5552d85034622ad3b6f231",
    };
    const handOnnx = manifest().files.filter((f) => f.path.startsWith("models/hand-gestures/") && f.path.endsWith(".onnx"));
    expect(handOnnx.map((f) => f.path)).toEqual([ASSET_PATHS.handModel]);
    expect(handOnnx[0].sha256).toBe(APPROVED);
    for (const [name, sha] of Object.entries(RETIRED)) expect(handOnnx[0].sha256, name).not.toBe(sha);
    const meta = JSON.parse(readFileSync(path.join(STAGED, ASSET_PATHS.handMetadata), "utf8"));
    expect([meta.modelVersion, meta.onnx, meta.onnxSha256, meta.provenance.promotedFrom]).toEqual(
      ["2.1.0", path.basename(ASSET_PATHS.handModel), APPROVED, "Hand V2 PALM cycle A2-FINAL"]);
  });
  it("workers load ONNX Runtime relative to themselves (works under any base URL)", () => {
    for (const w of [ASSET_PATHS.bodyWorker, ASSET_PATHS.handWorker]) {
      const src = readFileSync(path.join(STAGED, w), "utf8");
      expect(src).toContain('from "../onnxruntime/ort.wasm.min.mjs"');
      expect(src).toContain('new URL("../onnxruntime/", import.meta.url)');
    }
  });
});

describe("copy-assets CLI", () => {
  const run = (...args: string[]) => spawnSync(process.execPath, [CLI, ...args], { encoding: "utf8" });
  it("copies every asset, is idempotent, and refuses to clobber foreign files without --force", () => {
    const dir = mkdtempSync(path.join(tmpdir(), "mesdk-"));
    try {
      const target = path.join(dir, "public/motion-engine");
      const first = run("copy-assets", target);
      expect(first.status).toBe(0);
      expect(first.stdout).toMatch(/18 copied, 0 unchanged/);
      expect(sha256(path.join(target, ASSET_PATHS.handModel))).toBe(sha256(path.join(STAGED, ASSET_PATHS.handModel)));
      const second = run("copy-assets", target);
      expect(second.stdout).toMatch(/0 copied, 18 unchanged/);
      // an unrelated file in the directory is left alone
      writeFileSync(path.join(target, "mine.txt"), "x");
      expect(run("copy-assets", target).status).toBe(0);
      expect(readFileSync(path.join(target, "mine.txt"), "utf8")).toBe("x");
      // a foreign file at an asset path is not overwritten without --force
      const foreign = path.join(dir, "other");
      run("copy-assets", foreign);
      writeFileSync(path.join(foreign, "manifest.json"), "{}");
      writeFileSync(path.join(foreign, ASSET_PATHS.bodyMetadata), "{}");
      const refused = run("copy-assets", foreign);
      expect(refused.status).toBe(1);
      expect(refused.stderr).toMatch(/not placed by motion-engine-sdk/);
      expect(run("copy-assets", foreign, "--force").status).toBe(0);
      expect(sha256(path.join(foreign, ASSET_PATHS.bodyMetadata))).toBe(sha256(path.join(STAGED, ASSET_PATHS.bodyMetadata)));
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
  it("usage errors exit with code 2 and a clear message", () => {
    expect(run("copy-assets").status).toBe(2);
    expect(run("frobnicate").stderr).toMatch(/unknown command/);
    expect(run("copy-assets", "a", "--nope").status).toBe(2);
    expect(run("--help").status).toBe(0);
  });
});
