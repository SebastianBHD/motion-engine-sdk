/**
 * User-reported: hands pressed together (palms together / heart) in front of
 * the face; the hand tracker shows them touching in the image, but the body
 * model's 3D wrists are displaced apart, so the puppet showed a gap.
 * Full pipeline: RawTrackingFrame → normalizer → smoother → retargeter → X Bot.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { Object3D, Vector3 } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { Vec3 } from "@/math/types";
import { MotionPipeline } from "@/motion/MotionPipeline";
import { GLTFHumanoidRigAdapter } from "@/puppet/rig/GLTFHumanoidRigAdapter";
import { MIXAMO_BONE_MAP, MIXAMO_ENDPOINT_MAP } from "@/puppet/rig/mixamoBoneMap";
import { DEFAULT_BODY_OPTIONS } from "@/puppet/retargeting/BodyRetargeter";
import { MotionRetargeter } from "@/puppet/retargeting/MotionRetargeter";
import { HAND_KEYPOINT_NAMES } from "@/tracking/types/keypoints";
import type { RawHand } from "@/tracking/types/RawTrackingFrame";
import { imageOf, rawBody, rawFrame, rawHand } from "../fixtures/raw";

let scene: Object3D;
let rig: GLTFHumanoidRigAdapter;
beforeAll(async () => {
  const buf = readFileSync(path.join(__dirname, "../../public/models/characters/xbot.glb"));
  const gltf = await new GLTFLoader().parseAsync(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), "");
  scene = gltf.scene;
  rig = new GLTFHumanoidRigAdapter(scene, { boneMap: MIXAMO_BONE_MAP, endpointMap: MIXAMO_ENDPOINT_MAP });
});

const dist = (a: Vec3, b: Vec3) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

/** Moves a raw hand so its image wrist lands on `wristWorld`'s projection (shape preserved). */
function handAtImage(side: "left" | "right", wristWorld: Vec3): RawHand {
  const h = rawHand(side);
  const target = imageOf(wristWorld);
  const dx = target.x - h.keypoints.wrist.image.x;
  const dy = target.y - h.keypoints.wrist.image.y;
  for (const n of HAND_KEYPOINT_NAMES) h.keypoints[n].image = { x: h.keypoints[n].image.x + dx, y: h.keypoints[n].image.y + dy };
  return h;
}

// Where the hands REALLY are (touching, in front of the face)…
const TOUCH_POINT = { x: 0, y: 0.62, z: 0.28 };
// …and where the body model wrongly places its wrists (apart, like the report).
const bodyWithDisplacedWrists = () =>
  rawBody({
    leftElbow: { x: 0.3, y: 0.38, z: 0.12 },
    rightElbow: { x: -0.3, y: 0.38, z: 0.12 },
    leftWrist: { x: 0.14, y: 0.58, z: 0.26 },
    rightWrist: { x: -0.14, y: 0.58, z: 0.26 },
  });

function runPipeline(handIk = true) {
  const p = new MotionPipeline();
  const r = new MotionRetargeter(rig.description, { body: { ...DEFAULT_BODY_OPTIONS, handIk } });
  let step!: ReturnType<MotionPipeline["step"]>;
  let pose = r.update(null, 1 / 60);
  for (let i = 0; i < 60; i++) {
    step = p.step(
      rawFrame(i * 33, {
        body: bodyWithDisplacedWrists(),
        hands: [handAtImage("left", { ...TOUCH_POINT, x: 0.005 }), handAtImage("right", { ...TOUCH_POINT, x: -0.005 })],
      }),
    );
    for (let k = 0; k < 4; k++) pose = r.update(step.frame, 1 / 60);
  }
  rig.resetToRest();
  rig.applyPose(pose);
  scene.updateMatrixWorld(true);
  const w = (b: "leftHand" | "rightHand" | "head") => {
    const v = rig.getBoneWorldPosition(b, new Vector3())!;
    return { x: v.x, y: v.y, z: v.z };
  };
  return { step, left: w("leftHand"), right: w("rightHand"), head: w("head") };
}

describe("hands touching in the image stay touching (body wrists displaced)", () => {
  it("observation: hands are placed from their image position, not the displaced body wrists", () => {
    const { step } = runPipeline();
    const o = step.observation;
    expect(o.leftHand!.meta.anchor).toBe("imageProjected");
    expect(o.rightHand!.meta.anchor).toBe("imageProjected");
    const gap = dist(o.leftHand!.wrist.position, o.rightHand!.wrist.position);
    const bodyGap = dist(o.body!.leftWrist.position, o.body!.rightWrist.position);
    expect(bodyGap).toBeGreaterThan(0.25); // the body model's wrists are apart…
    expect(gap).toBeLessThan(0.03); // …but the hands touch
  });

  it("MotionFrame (smoothed puppet branch) keeps the hands together", () => {
    const { step } = runPipeline();
    expect(dist(step.frame.leftHand!.wrist.position, step.frame.rightHand!.wrist.position)).toBeLessThan(0.03);
  });

  it("the puppet's hands meet in front of its face", () => {
    const { left, right, head } = runPipeline(true);
    expect(dist(left, right)).toBeLessThan(0.06);
    expect((left.z + right.z) / 2).toBeGreaterThan(head.z);
  });
});
