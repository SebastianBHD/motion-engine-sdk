/**
 * Synthetic MediaPipe-shaped results for adapter tests. Only this fixture and
 * tracking/mediapipe know about landmark indices.
 */
import type { MPHandResult, MPLandmark, MPPoseResult } from "@/tracking/mediapipe/MediaPipeAdapter";
import { MP_POSE_INDEX } from "@/tracking/mediapipe/landmarkMapping";
import { createNeutralHandPose } from "@/motion/neutral";
import { handJointList } from "@/motion/topology";

/**
 * A person facing an UNMIRRORED camera. In image space their anatomical left
 * appears on the image RIGHT (larger x). World landmarks use MediaPipe's
 * camera axes: x image-right, y image-down, z away from camera, origin = hips.
 */
export function syntheticPose(): MPPoseResult {
  const image: MPLandmark[] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.95 }));
  const world: MPLandmark[] = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 0.95 }));
  const set = (name: keyof typeof MP_POSE_INDEX, img: [number, number], w: [number, number, number]) => {
    const i = MP_POSE_INDEX[name];
    image[i] = { x: img[0], y: img[1], z: 0, visibility: 0.95 };
    world[i] = { x: w[0], y: w[1], z: w[2], visibility: 0.95 };
  };
  // Left side of the subject = image right = MediaPipe world +x.
  set("leftShoulder", [0.6, 0.3], [0.18, -0.5, 0]);
  set("rightShoulder", [0.4, 0.3], [-0.18, -0.5, 0]);
  set("leftElbow", [0.63, 0.45], [0.22, -0.22, 0]);
  set("rightElbow", [0.37, 0.45], [-0.22, -0.22, 0]);
  set("leftWrist", [0.65, 0.58], [0.24, 0.03, -0.05]);
  set("rightWrist", [0.35, 0.58], [-0.24, 0.03, -0.05]);
  set("leftHip", [0.55, 0.6], [0.09, 0, 0]);
  set("rightHip", [0.45, 0.6], [-0.09, 0, 0]);
  set("leftKnee", [0.56, 0.78], [0.1, 0.43, 0]);
  set("rightKnee", [0.44, 0.78], [-0.1, 0.43, 0]);
  set("leftAnkle", [0.56, 0.95], [0.1, 0.85, 0]);
  set("rightAnkle", [0.44, 0.95], [-0.1, 0.85, 0]);
  set("leftEar", [0.53, 0.15], [0.075, -0.66, 0]);
  set("rightEar", [0.47, 0.15], [-0.075, -0.66, 0]);
  set("nose", [0.5, 0.16], [0, -0.64, -0.1]);
  return { landmarks: [image], worldLandmarks: [world] };
}

/**
 * One anatomically plausible open hand in MediaPipe conventions (world: meters,
 * hand-centered, x right / y down / z away; image: normalized). `imageWrist`
 * places it in the image; `label` is MediaPipe's raw handedness label.
 */
export function syntheticHand(imageWrist: { x: number; y: number }, label: "Left" | "Right", score = 0.9) {
  const joints = handJointList(createNeutralHandPose("right")); // canonical, MediaPipe hand order
  const w = joints[0].position;
  const world: MPLandmark[] = joints.map((j) => ({
    x: j.position.x - w.x,
    y: -(j.position.y - w.y),
    z: -(j.position.z - w.z),
    visibility: 0,
  }));
  // Image: 1 m of hand ≈ 1 normalized image unit (a ~0.18 m hand spans ~0.18 of the frame).
  const image: MPLandmark[] = world.map((p) => ({ x: imageWrist.x + p.x, y: imageWrist.y + p.y, z: 0, visibility: 0 }));
  return { image, world, handedness: [{ categoryName: label, score, index: 0, displayName: "" }] };
}

export function handResult(...hands: ReturnType<typeof syntheticHand>[]): MPHandResult {
  return {
    landmarks: hands.map((h) => h.image),
    worldLandmarks: hands.map((h) => h.world),
    handedness: hands.map((h) => h.handedness),
  };
}
