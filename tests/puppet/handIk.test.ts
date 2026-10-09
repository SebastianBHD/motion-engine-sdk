/**
 * Hand IK: contact between the hands, and hands relative to the face, must
 * survive retargeting onto rigs with different proportions. Direction copying
 * alone cannot guarantee that (the user-reported "heart shape in front of the
 * face" ended with the puppet's hands far apart).
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { Vector3 } from "three";
import { GLTFLoader, type GLTF } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { Vec3 } from "@/math/types";
import type { BodyJointName, MotionFrame } from "@/motion/types";
import { CHARACTERS } from "@/puppet/characters/characters";
import { createCharacterRig } from "@/puppet/characters/createCharacterRig";
import type { GLTFHumanoidRigAdapter } from "@/puppet/rig/GLTFHumanoidRigAdapter";
import type { HumanoidBoneName } from "@/puppet/rig/HumanoidRig";
import { DEFAULT_BODY_OPTIONS } from "@/puppet/retargeting/BodyRetargeter";
import { MotionRetargeter } from "@/puppet/retargeting/MotionRetargeter";
import { body, frame } from "../fixtures/motion";

/** Loads a character without textures (Node cannot decode images). */
async function load(url: string): Promise<GLTF> {
  const glb = readFileSync(path.join(__dirname, "../../public", url));
  const jsonLength = glb.readUInt32LE(12);
  const json = JSON.parse(glb.subarray(20, 20 + jsonLength).toString("utf8"));
  for (const k of ["images", "textures", "samplers", "materials"]) delete json[k];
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
  return new GLTFLoader().parseAsync(out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength), "");
}

function drive(gltf: GLTF, rig: GLTFHumanoidRigAdapter, f: MotionFrame, handIk: boolean) {
  const r = new MotionRetargeter(rig.description, { body: { ...DEFAULT_BODY_OPTIONS, handIk } });
  let pose = r.update(f, 1 / 60);
  for (let i = 0; i < 240; i++) pose = r.update(f, 1 / 60);
  rig.resetToRest();
  rig.applyPose(pose);
  gltf.scene.updateMatrixWorld(true);
  const pos = (b: HumanoidBoneName): Vec3 => {
    const v = rig.getBoneWorldPosition(b, new Vector3())!;
    return { x: v.x, y: v.y, z: v.z };
  };
  return pos;
}

const dist = (a: Vec3, b: Vec3) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

// User poses (canonical, pelvis-relative meters). Elbows out and slightly down,
// forearms converging so the wrists meet.
const HEART_IN_FRONT_OF_FACE: Partial<Record<BodyJointName, Vec3>> = {
  leftShoulder: { x: 0.18, y: 0.5, z: 0 },
  rightShoulder: { x: -0.18, y: 0.5, z: 0 },
  leftElbow: { x: 0.32, y: 0.4, z: 0.14 },
  rightElbow: { x: -0.32, y: 0.4, z: 0.14 },
  leftWrist: { x: 0.03, y: 0.64, z: 0.3 },
  rightWrist: { x: -0.03, y: 0.64, z: 0.3 },
};
const CLAP_AT_CHEST: Partial<Record<BodyJointName, Vec3>> = {
  leftShoulder: { x: 0.18, y: 0.5, z: 0 },
  rightShoulder: { x: -0.18, y: 0.5, z: 0 },
  leftElbow: { x: 0.26, y: 0.26, z: 0.12 },
  rightElbow: { x: -0.26, y: 0.26, z: 0.12 },
  leftWrist: { x: 0.015, y: 0.36, z: 0.34 },
  rightWrist: { x: -0.015, y: 0.36, z: 0.34 },
};

describe.each(CHARACTERS)("hand IK on $name", (character) => {
  it("a heart shape in front of the face keeps the hands together, in front of the head", async () => {
    const gltf = await load(character.url);
    const rig = createCharacterRig(character, gltf);
    const f = frame({ body: body(HEART_IN_FRONT_OF_FACE) });
    const withIk = drive(gltf, rig, f, true);
    const ikGap = dist(withIk("leftHand"), withIk("rightHand"));
    const head = withIk("head");
    const handsMid = { x: (withIk("leftHand").x + withIk("rightHand").x) / 2, y: (withIk("leftHand").y + withIk("rightHand").y) / 2, z: (withIk("leftHand").z + withIk("rightHand").z) / 2 };
    const noIk = drive(gltf, rig, f, false);
    const directionGap = dist(noIk("leftHand"), noIk("rightHand"));

    expect(ikGap, `IK wrist gap ${ikGap.toFixed(3)} m`).toBeLessThan(0.1);
    expect(ikGap).toBeLessThan(directionGap);
    expect(handsMid.z).toBeGreaterThan(head.z); // in front of the head
    expect(Math.abs(handsMid.y - head.y)).toBeLessThan(0.25); // around face height
    expect(Math.abs(handsMid.x)).toBeLessThan(0.05); // centred
  });

  it("clapping at the chest keeps the wrists touching", async () => {
    const gltf = await load(character.url);
    const rig = createCharacterRig(character, gltf);
    const pos = drive(gltf, rig, frame({ body: body(CLAP_AT_CHEST) }), true);
    expect(dist(pos("leftHand"), pos("rightHand"))).toBeLessThan(0.06);
  });

  it("an arm stretched sideways stays straight (reach is clamped, never overstretched)", async () => {
    const gltf = await load(character.url);
    const rig = createCharacterRig(character, gltf);
    const pos = drive(
      gltf,
      rig,
      frame({ body: body({ leftShoulder: { x: 0.18, y: 0.5, z: 0 }, leftElbow: { x: 0.46, y: 0.5, z: 0 }, leftWrist: { x: 0.74, y: 0.5, z: 0 } }) }),
      true,
    );
    const a = pos("leftUpperArm");
    const e = pos("leftLowerArm");
    const w = pos("leftHand");
    const straightness = dist(a, w) / (dist(a, e) + dist(e, w));
    expect(straightness).toBeGreaterThan(0.99);
    expect(w.x).toBeGreaterThan(e.x); // pointing to the subject's left
  });
});
