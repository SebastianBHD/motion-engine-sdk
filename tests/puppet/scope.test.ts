/**
 * TrackingMode puppet presentation and neutral fill, including a REAL frame captured by the user
 * (close to the camera: hips invisible, elbows low-confidence, right hand fully
 * tracked) that previously produced a T-posed arm and a twisted torso.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { Object3D, Vector3 } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { Vec3 } from "@/math/types";
import { normalize, sub } from "@/math/vec3";
import { parseMotionFrame } from "@/motion/serialization";
import type { MotionFrame } from "@/motion/types";
import { fingerChain } from "@/motion/topology";
import { GLTFHumanoidRigAdapter } from "@/puppet/rig/GLTFHumanoidRigAdapter";
import { MIXAMO_BONE_MAP, MIXAMO_ENDPOINT_MAP } from "@/puppet/rig/mixamoBoneMap";
import type { HumanoidBoneName } from "@/puppet/rig/HumanoidRig";
import { MotionRetargeter } from "@/puppet/retargeting/MotionRetargeter";
import { fillUnobservedLimbs, presentFrameForPuppet } from "@/puppet/retargeting/puppetPresentation";
import type { TrackingMode } from "@/motion/trackingMode";
import { body, frame } from "../fixtures/motion";

const closeup: MotionFrame = parseMotionFrame(readFileSync(path.join(__dirname, "../fixtures/closeup-right-hand.json"), "utf8"));

let scene: Object3D;
let rig: GLTFHumanoidRigAdapter;
beforeAll(async () => {
  const buf = readFileSync(path.join(__dirname, "../../public/models/characters/xbot.glb"));
  const gltf = await new GLTFLoader().parseAsync(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), "");
  scene = gltf.scene;
  rig = new GLTFHumanoidRigAdapter(scene, { boneMap: MIXAMO_BONE_MAP, endpointMap: MIXAMO_ENDPOINT_MAP });
});

const dirBetween = (a: Vec3, b: Vec3) => normalize(sub(b, a))!;
const dot = (a: Vec3, b: Vec3) => a.x * b.x + a.y * b.y + a.z * b.z;
function dir(a: HumanoidBoneName, b: HumanoidBoneName): Vec3 {
  scene.updateMatrixWorld(true);
  const pa = rig.getBoneWorldPosition(a, new Vector3())!;
  const pb = rig.getBoneWorldPosition(b, new Vector3())!;
  return dirBetween(pa, pb);
}
function drive(f: MotionFrame, trackingMode: TrackingMode) {
  const r = new MotionRetargeter(rig.description, { trackingMode });
  let pose = r.update(f, 1 / 60);
  for (let i = 0; i < 240; i++) pose = r.update(f, 1 / 60);
  rig.resetToRest();
  rig.applyPose(pose);
  return pose;
}

describe("neutral fill", () => {
  it("unseen arm segments hang down instead of taking the rig's T-pose", () => {
    const b = body();
    b.leftElbow.confidence = 0.05;
    b.leftWrist.confidence = 0.05;
    b.leftElbow.position = { x: 0.6, y: 0.5, z: 0 }; // garbage sideways estimate
    const filled = fillUnobservedLimbs(b);
    expect(dirBetween(filled.leftShoulder.position, filled.leftElbow.position).y).toBeLessThan(-0.9);
  });

  it("fully observed limbs are left exactly as measured", () => {
    const b = body();
    expect(fillUnobservedLimbs(b)).toEqual(b);
  });

  it("never modifies the input MotionFrame", () => {
    const copy = structuredClone(closeup);
    presentFrameForPuppet(closeup, "handsOnly");
    presentFrameForPuppet(closeup, "upperBody");
    expect(closeup).toEqual(copy);
  });
});

describe("user's close-up frame", () => {
  it("full body: an unobserved arm hangs naturally; an arm whose HAND is observed reaches it (hand IK); torso upright", () => {
    drive(closeup, "fullBody");
    // Left: arm and hand both unreliable → neutral fill, hangs.
    expect(dir("leftUpperArm", "leftLowerArm").y).toBeLessThan(-0.8);
    // Right: the pose model barely sees the arm, but the right HAND is tracked
    // (confidence 1) at face height → the arm reaches up to it.
    scene.updateMatrixWorld(true);
    const hand = rig.getBoneWorldPosition("rightHand", new Vector3())!;
    const shoulder = rig.getBoneWorldPosition("rightUpperArm", new Vector3())!;
    expect(hand.y).toBeGreaterThan(shoulder.y);
    expect(dir("hips", "neck").y).toBeGreaterThan(0.95);
  });

  it("upper body: legs stand still and there is no root motion", () => {
    const pose = drive(closeup, "upperBody");
    expect(dir("leftUpperLeg", "leftLowerLeg").y).toBeLessThan(-0.97);
    expect(dir("rightLowerLeg", "rightFoot").y).toBeLessThan(-0.97);
    expect(Math.hypot(pose.hipsOffset.x, pose.hipsOffset.y, pose.hipsOffset.z)).toBeLessThan(1e-3);
  });

  it("hands only: body frozen in the presentation pose, fingers follow the real hand (only the right hand is tracked)", () => {
    const pose = drive(closeup, "handsOnly");
    // Presentation: the observed (right) forearm forward, the unobserved left arm hanging, legs straight.
    expect(dir("rightLowerArm", "rightHand").z).toBeGreaterThan(0.8);
    expect(dir("leftUpperArm", "leftLowerArm").y).toBeLessThan(-0.9);
    expect(dir("leftUpperLeg", "leftLowerLeg").y).toBeLessThan(-0.97);
    expect(Math.hypot(pose.hipsOffset.x, pose.hipsOffset.y, pose.hipsOffset.z)).toBeLessThan(1e-3);
    // Fingers reproduce the measured segment directions.
    const hand = closeup.rightHand!;
    const [mcp, pip, dip] = fingerChain(hand, "index");
    expect(dot(dir("rightIndexProximal", "rightIndexIntermediate"), dirBetween(mcp.position, pip.position))).toBeGreaterThan(0.97);
    expect(dot(dir("rightIndexIntermediate", "rightIndexDistal"), dirBetween(pip.position, dip.position))).toBeGreaterThan(0.97);
  });

  it("hands only: the body does not move when the tracked body changes", () => {
    const moved = structuredClone(closeup);
    moved.body.leftElbow = { position: { x: 0.2, y: 0.8, z: 0 }, confidence: 1 };
    moved.body.leftWrist = { position: { x: 0.22, y: 1.1, z: 0 }, confidence: 1 };
    drive(closeup, "handsOnly");
    const before = dir("leftUpperArm", "leftLowerArm");
    drive(moved, "handsOnly");
    expect(dot(dir("leftUpperArm", "leftLowerArm"), before)).toBeGreaterThan(0.9999);
  });
});

describe("hands only with BOTH hands tracked", () => {
  it("presents both forearms in front and moves each tracked hand onto its presented wrist", () => {
    const both = structuredClone(closeup);
    both.leftHand = structuredClone(closeup.rightHand);
    const presented = presentFrameForPuppet(both, "handsOnly");
    for (const side of ["left", "right"] as const) {
      expect(presented[`${side}Hand`]!.wrist.position).toEqual(presented.body[`${side}Wrist`].position);
      expect(presented.body[`${side}Wrist`].position.z).toBeGreaterThan(0.2); // forearm raised in front
    }
    expect(presented.root.confidence).toBe(0);
  });
});

describe("tracking mode does not change full-body behaviour for well-tracked frames", () => {
  it("arms raised are still reproduced in full body mode", () => {
    drive(frame({ body: body({ leftElbow: { x: 0.2, y: 0.78, z: 0 }, leftWrist: { x: 0.22, y: 1.06, z: 0 } }) }), "fullBody");
    expect(dir("leftUpperArm", "leftLowerArm").y).toBeGreaterThan(0.95);
  });
});
