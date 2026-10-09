/**
 * Every registered character must work with the SAME retargeting code: load
 * the real asset, build its rig through its convention, and check orientation,
 * limb retargeting, left/right chirality and finger geometry.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { Vector3 } from "three";
import { GLTFLoader, type GLTF } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { Vec3 } from "@/math/types";
import { normalize, sub } from "@/math/vec3";
import { CHARACTERS } from "@/puppet/characters/characters";
import { createCharacterRig } from "@/puppet/characters/createCharacterRig";
import { REQUIRED_BONES, type HumanoidBoneName } from "@/puppet/rig/HumanoidRig";
import type { GLTFHumanoidRigAdapter } from "@/puppet/rig/GLTFHumanoidRigAdapter";
import { MotionRetargeter } from "@/puppet/retargeting/MotionRetargeter";
import { DEFAULT_BODY_OPTIONS } from "@/puppet/retargeting/BodyRetargeter";
import type { MotionFrame } from "@/motion/types";
import { body, frame, leftHandTPose, T_POSE_ARMS } from "../fixtures/motion";

/**
 * Textures cannot be decoded in Node, and only the skeleton matters here, so
 * the GLB's JSON chunk is rewritten without images/textures/materials before
 * parsing. (The `parser.json` VRM extension data is kept intact.)
 */
function withoutTextures(glb: Buffer): ArrayBuffer {
  const jsonLength = glb.readUInt32LE(12);
  const json = JSON.parse(glb.subarray(20, 20 + jsonLength).toString("utf8"));
  delete json.images;
  delete json.textures;
  delete json.samplers;
  delete json.materials;
  for (const mesh of json.meshes ?? []) for (const prim of mesh.primitives ?? []) delete prim.material;
  json.extensionsUsed = (json.extensionsUsed ?? []).filter((e: string) => !/texture|material/i.test(e));
  json.extensionsRequired = (json.extensionsRequired ?? []).filter((e: string) => !/texture|material/i.test(e));
  let jsonBuf = Buffer.from(JSON.stringify(json), "utf8");
  jsonBuf = Buffer.concat([jsonBuf, Buffer.alloc((4 - (jsonBuf.length % 4)) % 4, 0x20)]);
  const bin = glb.subarray(20 + jsonLength);
  const header = Buffer.alloc(20);
  header.writeUInt32LE(0x46546c67, 0);
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(20 + jsonBuf.length + bin.length, 8);
  header.writeUInt32LE(jsonBuf.length, 12);
  header.writeUInt32LE(0x4e4f534a, 16);
  const out = Buffer.concat([header, jsonBuf, bin]);
  return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
}

async function load(url: string): Promise<GLTF> {
  const glb = readFileSync(path.join(__dirname, "../../public", url));
  return new GLTFLoader().parseAsync(withoutTextures(glb), "");
}

const dirBetween = (a: Vec3, b: Vec3) => normalize(sub(b, a))!;
const dot = (a: Vec3, b: Vec3) => a.x * b.x + a.y * b.y + a.z * b.z;

function harness(gltf: GLTF, rig: GLTFHumanoidRigAdapter) {
  const pos = (bone: HumanoidBoneName) => {
    gltf.scene.updateMatrixWorld(true);
    const v = rig.getBoneWorldPosition(bone, new Vector3())!;
    return { x: v.x, y: v.y, z: v.z };
  };
  const dir = (a: HumanoidBoneName, b: HumanoidBoneName) => dirBetween(pos(a), pos(b));
  const drive = (f: MotionFrame) => {
    // Direction-copy mode: verifies per-segment direction reproduction on every rig.
    const r = new MotionRetargeter(rig.description, { body: { ...DEFAULT_BODY_OPTIONS, handIk: false } });
    let pose = r.update(f, 1 / 60);
    for (let i = 0; i < 240; i++) pose = r.update(f, 1 / 60);
    rig.resetToRest();
    rig.applyPose(pose);
  };
  return { pos, dir, drive };
}

describe.each(CHARACTERS)("character: $name", (character) => {
  it("loads without animation clips and maps all required and finger bones", async () => {
    const gltf = await load(character.url);
    expect(gltf.animations).toHaveLength(0);
    const rig = createCharacterRig(character, gltf);
    for (const bone of REQUIRED_BONES) expect(rig.description.bones[bone], bone).toBeDefined();
    for (const s of ["left", "right"] as const) {
      for (const f of ["ThumbProximal", "IndexProximal", "IndexIntermediate", "MiddleDistal", "PinkyProximal"]) {
        expect(rig.description.bones[`${s}${f}` as HumanoidBoneName], `${s}${f}`).toBeDefined();
      }
    }
  });

  it("is expressed in canonical space: upright, left side at +X, facing +Z", async () => {
    const gltf = await load(character.url);
    const b = createCharacterRig(character, gltf).description.bones;
    expect(b.head!.restPosition.y).toBeGreaterThan(b.hips!.restPosition.y);
    expect(b.leftUpperArm!.restPosition.x).toBeGreaterThan(b.rightUpperArm!.restPosition.x);
    expect(b.leftToes!.restPosition.z).toBeGreaterThan(b.leftFoot!.restPosition.z);
  });

  it("reproduces limb directions and anatomical sides", async () => {
    const gltf = await load(character.url);
    const rig = createCharacterRig(character, gltf);
    const { dir, drive } = harness(gltf, rig);
    // Left elbow bent 90° forward, right arm hanging down.
    const f = frame({
      body: body({ ...T_POSE_ARMS, leftWrist: { x: 0.46, y: 0.5, z: 0.28 }, rightElbow: { x: -0.2, y: 0.22, z: 0 }, rightWrist: { x: -0.22, y: -0.06, z: 0 } }),
    });
    drive(f);
    expect(dot(dir("leftUpperArm", "leftLowerArm"), { x: 1, y: 0, z: 0 })).toBeGreaterThan(0.99);
    expect(dot(dir("leftLowerArm", "leftHand"), { x: 0, y: 0, z: 1 })).toBeGreaterThan(0.99);
    expect(dir("rightUpperArm", "rightLowerArm").y).toBeLessThan(-0.95);
  });

  it("reproduces legs: standing straight, and a raised thigh with the shin hanging down", async () => {
    const gltf = await load(character.url);
    const rig = createCharacterRig(character, gltf);
    const { dir, drive } = harness(gltf, rig);
    drive(frame({ body: body() }));
    expect(dir("leftUpperLeg", "leftLowerLeg").y, "standing thigh").toBeLessThan(-0.97);
    expect(dir("rightLowerLeg", "rightFoot").y, "standing shin").toBeLessThan(-0.97);
    const knee = { x: 0.1, y: -0.05, z: 0.42 };
    drive(frame({ body: body({ leftKnee: knee, leftAnkle: { x: 0.1, y: -0.47, z: 0.42 }, leftToe: { x: 0.11, y: -0.52, z: 0.55 } }) }));
    expect(dot(dir("leftUpperLeg", "leftLowerLeg"), dirBetween({ x: 0.09, y: 0, z: 0 }, knee)), "raised thigh").toBeGreaterThan(0.99);
    expect(dir("leftLowerLeg", "leftFoot").y, "hanging shin").toBeLessThan(-0.98);
    expect(dir("rightUpperLeg", "rightLowerLeg").y, "other leg").toBeLessThan(-0.97);
  });

  it("reproduces finger geometry (peace sign) segment by segment", async () => {
    const gltf = await load(character.url);
    const rig = createCharacterRig(character, gltf);
    const { dir, drive } = harness(gltf, rig);
    const hand = leftHandTPose(T_POSE_ARMS.leftWrist!, { thumb: 0.5, ring: 1.3, pinky: 1.3 });
    drive(frame({ body: body(T_POSE_ARMS), leftHand: hand }));
    const checks: Array<[HumanoidBoneName, HumanoidBoneName, Vec3, Vec3]> = [
      ["leftIndexProximal", "leftIndexIntermediate", hand.index.mcp.position, hand.index.pip.position],
      ["leftIndexIntermediate", "leftIndexDistal", hand.index.pip.position, hand.index.dip.position],
      ["leftRingProximal", "leftRingIntermediate", hand.ring.mcp.position, hand.ring.pip.position],
      ["leftRingIntermediate", "leftRingDistal", hand.ring.pip.position, hand.ring.dip.position],
      ["leftThumbProximal", "leftThumbDistal", hand.thumb.mcp.position, hand.thumb.ip.position],
    ];
    for (const [a, b, from, to] of checks) {
      expect(dot(dir(a, b), dirBetween(from, to)), `${a}`).toBeGreaterThan(0.97);
    }
  });
});
