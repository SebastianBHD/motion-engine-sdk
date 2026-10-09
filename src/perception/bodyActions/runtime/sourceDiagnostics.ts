import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import type { BodyKeypointName } from "@/tracking/types/keypoints";

export const SOURCE_DIAGNOSTIC_JOINTS = ["leftWrist", "rightWrist", "leftKnee", "rightKnee", "leftAnkle", "rightAnkle"] as const satisfies readonly BodyKeypointName[];
export type BodySourceDiagnostics = {
  timestampMs: number;
  joints: Record<typeof SOURCE_DIAGNOSTIC_JOINTS[number], { inFrame: boolean | null; confidence: number | null }>;
};
/** Diagnostic-only bounds check on project-owned, named, unmirrored source keypoints. No link to model validity. */
export function snapshotBodySource(raw: RawTrackingFrame): BodySourceDiagnostics {
  return {
    timestampMs: raw.timestamp,
    joints: Object.fromEntries(SOURCE_DIAGNOSTIC_JOINTS.map(name => {
      const point = raw.body?.keypoints[name];
      const finite = point && Number.isFinite(point.image.x) && Number.isFinite(point.image.y);
      return [name, {
        inFrame: finite ? point.image.x >= 0 && point.image.x <= 1 && point.image.y >= 0 && point.image.y <= 1 : null,
        confidence: point && Number.isFinite(point.confidence) ? point.confidence : null,
      }];
    })) as BodySourceDiagnostics["joints"],
  };
}
