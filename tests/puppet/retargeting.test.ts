/**
 * End-to-end retargeting on the REAL mannequin asset: MotionFrame →
 * MotionRetargeter → GLTFHumanoidRigAdapter → three.js bones, then measure
 * the resulting bone directions in world space and compare them with the
 * joint directions in the MotionFrame.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { Object3D, Vector3 } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { Vec3 } from "@/math/types";
import { isFiniteQuat } from "@/math/quat";
import { normalize, sub } from "@/math/vec3";
import { GLTFHumanoidRigAdapter } from "@/puppet/rig/GLTFHumanoidRigAdapter";
import { MIXAMO_BONE_MAP, MIXAMO_ENDPOINT_MAP } from "@/puppet/rig/mixamoBoneMap";
import { HUMANOID_BONE_NAMES, type HumanoidBoneName } from "@/puppet/rig/HumanoidRig";
import { MotionRetargeter } from "@/puppet/retargeting/MotionRetargeter";
import { DEFAULT_BODY_OPTIONS } from "@/puppet/retargeting/BodyRetargeter";
import type { MotionFrame } from "@/motion/types";
import { body, frame, leftHandTPose, T_POSE_ARMS } from "../fixtures/motion";

let scene: Object3D;
let rig: GLTFHumanoidRigAdapter;

beforeAll(async () => {
  const buf = readFileSync(path.join(__dirname, "../../public/models/characters/xbot.glb"));
  const arrayBuffer = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const gltf = await new GLTFLoader().parseAsync(arrayBuffer, "");
  scene = gltf.scene;
  expect(gltf.animations).toHaveLength(0); // asset prep stripped every clip
  rig = new GLTFHumanoidRigAdapter(scene, { boneMap: MIXAMO_BONE_MAP, endpointMap: MIXAMO_ENDPOINT_MAP });
});

const nodeOf = (bone: HumanoidBoneName) => scene.getObjectByName(MIXAMO_BONE_MAP[bone]!.replace(":", ""))!;
const worldPos = (o: Object3D) => o.getWorldPosition(new Vector3());

/** World direction of a bone = from its joint to its child joint. */
function boneDir(from: HumanoidBoneName, to: HumanoidBoneName | Object3D): Vec3 {
  scene.updateMatrixWorld(true);
  const a = worldPos(nodeOf(from));
  const b = worldPos(typeof to === "string" ? nodeOf(to) : to);
  return normalize({ x: b.x - a.x, y: b.y - a.y, z: b.z - a.z })!;
}

const dirBetween = (a: Vec3, b: Vec3) => normalize(sub(b, a))!;
const dot = (a: Vec3, b: Vec3) => a.x * b.x + a.y * b.y + a.z * b.z;

/**
 * Direction-copy mode (hand IK off): these tests verify that each bone
 * reproduces the measured segment direction exactly. Hand IK is tested
 * separately (tests/puppet/handIk.test.ts).
 */
const directionMode = () => new MotionRetargeter(rig.description, { body: { ...DEFAULT_BODY_OPTIONS, handIk: false } });

/** Runs the retargeter to convergence and applies the result. */
function drive(f: MotionFrame | null, retargeter = directionMode()) {
  let pose = retargeter.update(f, 1 / 60);
  for (let i = 0; i < 240; i++) pose = retargeter.update(f, 1 / 60);
  rig.resetToRest();
  rig.applyPose(pose);
  return pose;
}

describe("rig adapter", () => {
  it("maps every humanoid bone of the Mixamo mannequin, including all finger bones", () => {
    const mapped = HUMANOID_BONE_NAMES.filter((b) => rig.description.bones[b]);
    expect(mapped).toHaveLength(HUMANOID_BONE_NAMES.length);
    expect(Object.keys(rig.description.endpoints)).toHaveLength(10);
  });

  it("reports a canonical rest pose: faces +Z, left side at +X, T-pose arms", () => {
    const b = rig.description.bones;
    expect(b.leftUpperArm!.restPosition.x).toBeGreaterThan(0);
    expect(b.rightUpperArm!.restPosition.x).toBeLessThan(0);
    expect(b.leftHand!.restPosition.x).toBeGreaterThan(b.leftLowerArm!.restPosition.x);
    expect(b.leftToes!.restPosition.z).toBeGreaterThan(b.leftFoot!.restPosition.z); // toes point forward
    expect(b.hips!.restPosition.y).toBeGreaterThan(0.8); // meters
  });

  it("with no data, the pose converges to (and stays at) the exact rest pose", () => {
    const before = HUMANOID_BONE_NAMES.map((b) => nodeOf(b).quaternion.clone());
    drive(null);
    HUMANOID_BONE_NAMES.forEach((b, i) => expect(nodeOf(b).quaternion.angleTo(before[i])).toBeLessThan(1e-5));
  });
});

describe("upper body", () => {
  it("reproduces arms hanging down (continuous shoulder adduction)", () => {
    drive(frame({ body: body() }));
    const b = body();
    expect(dot(boneDir("leftUpperArm", "leftLowerArm"), dirBetween(b.leftShoulder.position, b.leftElbow.position))).toBeGreaterThan(0.995);
    expect(dot(boneDir("rightLowerArm", "rightHand"), dirBetween(b.rightElbow.position, b.rightWrist.position))).toBeGreaterThan(0.995);
  });

  it("reproduces a 90° elbow flexion with the forearm pointing forward", () => {
    const f = frame({
      body: body({ ...T_POSE_ARMS, leftElbow: { x: 0.46, y: 0.5, z: 0 }, leftWrist: { x: 0.46, y: 0.5, z: 0.28 } }),
    });
    drive(f);
    expect(dot(boneDir("leftUpperArm", "leftLowerArm"), { x: 1, y: 0, z: 0 })).toBeGreaterThan(0.995);
    expect(dot(boneDir("leftLowerArm", "leftHand"), { x: 0, y: 0, z: 1 })).toBeGreaterThan(0.995);
  });

  it("gradual flexion produces gradual forearm motion (no switching)", () => {
    const angles = [0, 20, 40, 60, 80].map((deg) => {
      const a = (deg * Math.PI) / 180;
      drive(frame({ body: body({ ...T_POSE_ARMS, leftWrist: { x: 0.46 + 0.28 * Math.cos(a), y: 0.5, z: 0.28 * Math.sin(a) } }) }));
      const d = boneDir("leftLowerArm", "leftHand");
      return (Math.atan2(d.z, d.x) * 180) / Math.PI;
    });
    angles.forEach((got, i) => expect(got).toBeCloseTo(i * 20, 0));
  });

  it("keeps anatomical sides: raising the subject's LEFT arm raises the rig's LEFT arm (+X side)", () => {
    drive(frame({ body: body({ leftElbow: { x: 0.2, y: 0.78, z: 0 }, leftWrist: { x: 0.22, y: 1.06, z: 0 } }) }));
    expect(boneDir("leftUpperArm", "leftLowerArm").y).toBeGreaterThan(0.95);
    expect(boneDir("rightUpperArm", "rightLowerArm").y).toBeLessThan(-0.9);
    expect(worldPos(nodeOf("leftHand")).x).toBeGreaterThan(0);
  });

  it("leans the torso sideways", () => {
    const tilt = 0.25; // rad, toward the subject's left
    const up = { x: Math.sin(tilt), y: Math.cos(tilt), z: 0 };
    const lean = (p: Vec3) => ({ x: p.x * Math.cos(tilt) + p.y * up.x, y: -p.x * Math.sin(tilt) + p.y * up.y, z: p.z });
    const b = body();
    const o: Record<string, Vec3> = {};
    for (const n of ["leftShoulder", "rightShoulder", "leftElbow", "rightElbow", "leftWrist", "rightWrist", "leftEar", "rightEar", "leftEye", "rightEye"] as const) {
      o[n] = lean(b[n].position);
    }
    drive(frame({ body: body(o) }));
    const spineUp = boneDir("hips", "neck");
    expect(spineUp.x).toBeGreaterThan(0.12);
  });
});

describe("lower body", () => {
  it("reproduces a raised thigh with the knee bent (shin hanging down)", () => {
    const f = frame({
      body: body({ leftKnee: { x: 0.1, y: -0.05, z: 0.42 }, leftAnkle: { x: 0.1, y: -0.47, z: 0.42 }, leftToe: { x: 0.11, y: -0.52, z: 0.55 } }),
    });
    drive(f);
    expect(dot(boneDir("leftUpperLeg", "leftLowerLeg"), dirBetween({ x: 0.09, y: 0, z: 0 }, { x: 0.1, y: -0.05, z: 0.42 }))).toBeGreaterThan(0.995);
    expect(boneDir("leftLowerLeg", "leftFoot").y).toBeLessThan(-0.99);
    // Right leg untouched: still pointing down.
    expect(boneDir("rightUpperLeg", "rightLowerLeg").y).toBeLessThan(-0.98);
  });

  it("applies root motion (a jump moves the hips up)", () => {
    const r = new MotionRetargeter(rig.description);
    const standing = frame({ body: body() });
    drive(standing, r);
    const jump = frame({ body: body(), root: { position: { x: 0, y: 0.3, z: -2 }, confidence: 1 } });
    const pose = drive(jump, r);
    expect(pose.hipsOffset.y).toBeCloseTo(0.3, 2);
  });
});

describe("fingers", () => {
  const cases: Array<[string, Parameters<typeof leftHandTPose>[1]]> = [
    ["open hand", {}],
    ["fist", { thumb: 0.5, index: 1.3, middle: 1.3, ring: 1.3, pinky: 1.3 }],
    ["index pointing", { thumb: 0.5, middle: 1.3, ring: 1.3, pinky: 1.3 }],
    ["peace sign", { thumb: 0.5, ring: 1.3, pinky: 1.3 }],
    ["middle finger only", { thumb: 0.5, index: 1.3, ring: 1.3, pinky: 1.3 }],
    ["thumb only", { index: 1.3, middle: 1.3, ring: 1.3, pinky: 1.3 }],
  ];

  for (const [label, curl] of cases) {
    it(`reproduces "${label}" through per-segment geometry`, () => {
      const hand = leftHandTPose(T_POSE_ARMS.leftWrist!, curl);
      drive(frame({ body: body(T_POSE_ARMS), leftHand: hand }));
      const chains: Array<[HumanoidBoneName[], string, Vec3[]]> = [
        [["leftIndexProximal", "leftIndexIntermediate", "leftIndexDistal"], "LeftHandIndex4", [hand.index.mcp, hand.index.pip, hand.index.dip, hand.index.tip].map((j) => j.position)],
        [["leftMiddleProximal", "leftMiddleIntermediate", "leftMiddleDistal"], "LeftHandMiddle4", [hand.middle.mcp, hand.middle.pip, hand.middle.dip, hand.middle.tip].map((j) => j.position)],
        [["leftPinkyProximal", "leftPinkyIntermediate", "leftPinkyDistal"], "LeftHandPinky4", [hand.pinky.mcp, hand.pinky.pip, hand.pinky.dip, hand.pinky.tip].map((j) => j.position)],
        [["leftThumbMetacarpal", "leftThumbProximal", "leftThumbDistal"], "LeftHandThumb4", [hand.thumb.cmc, hand.thumb.mcp, hand.thumb.ip, hand.thumb.tip].map((j) => j.position)],
      ];
      for (const [bones, tipName, pts] of chains) {
        bones.forEach((bone, i) => {
          const next = i < 2 ? bones[i + 1] : scene.getObjectByName(`mixamorig${tipName}`)!;
          const got = boneDir(bone, next);
          const want = dirBetween(pts[i], pts[i + 1]);
          expect(dot(got, want), `${label}: ${bone}`).toBeGreaterThan(0.97);
        });
      }
    });
  }
});

describe("robustness", () => {
  it("never produces invalid rotations from garbage input", () => {
    const bad = body();
    bad.leftElbow.position = { x: NaN, y: Infinity, z: 0 };
    bad.leftShoulder.position = { ...bad.leftWrist.position }; // coincident joints
    bad.rightHip.position = { ...bad.leftHip.position }; // degenerate hip line
    const r = new MotionRetargeter(rig.description);
    for (let i = 0; i < 30; i++) {
      const pose = r.update(frame({ body: bad }), 1 / 60);
      for (const q of Object.values(pose.rotations)) expect(isFiniteQuat(q)).toBe(true);
      expect(Number.isFinite(pose.hipsOffset.x + pose.hipsOffset.y + pose.hipsOffset.z)).toBe(true);
    }
  });

  it("limits angular speed: a sudden 180° flip is spread over several frames", () => {
    const r = new MotionRetargeter(rig.description);
    const up = frame({ body: body({ ...T_POSE_ARMS, leftElbow: { x: 0.18, y: 0.78, z: 0 }, leftWrist: { x: 0.18, y: 1.06, z: 0 } }) });
    const down = frame({ body: body() });
    for (let i = 0; i < 120; i++) r.update(up, 1 / 60);
    const before = r.update(up, 1 / 60).rotations.leftUpperArm!;
    const after = r.update(down, 1 / 60).rotations.leftUpperArm!;
    const d = Math.abs(before.x * after.x + before.y * after.y + before.z * after.z + before.w * after.w);
    expect(2 * Math.acos(Math.min(1, d))).toBeLessThanOrEqual(4 * Math.PI * (1 / 60) + 1e-6);
  });
});
