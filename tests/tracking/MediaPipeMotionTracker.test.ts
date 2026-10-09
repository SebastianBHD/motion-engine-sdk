/**
 * Frame synchronization: pose and hands must run on the SAME immutable image,
 * and the pinned frame must always be released. Uses injected fake detectors
 * and minimal DOM/WebCodecs stand-ins (Node has neither).
 */
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { handResult, syntheticHand, syntheticPose } from "../fixtures/mediapipe";
import type { MPHandResult, MPPoseResult } from "@/tracking/mediapipe/MediaPipeAdapter";
import { MediaPipeMotionTracker, type Detector } from "@/tracking/mediapipe/MediaPipeMotionTracker";

const TEST_ASSETS = { wasmPath: "https://test/mediapipe/wasm", poseModels: { full: "https://test/pose_full.task", lite: "https://test/pose_lite.task" }, handModel: "https://test/hand.task" };

class FakeVideo {
  videoWidth = 1280;
  videoHeight = 720;
}
class FakeVideoFrame {
  static created: FakeVideoFrame[] = [];
  closed = false;
  displayWidth: number;
  displayHeight: number;
  constructor(readonly source: FakeVideo, readonly init?: { timestamp?: number }) {
    this.displayWidth = source.videoWidth;
    this.displayHeight = source.videoHeight;
    FakeVideoFrame.created.push(this);
  }
  close() {
    this.closed = true;
  }
}

function fakeDetector<R>(result: R | null, calls: unknown[], opts: { throws?: boolean } = {}): Detector<R> {
  return {
    delegate: "FAKE",
    initialize: async () => {},
    dispose: () => {},
    detect: (source) => {
      calls.push(source);
      if (opts.throws) throw new Error("boom");
      return result;
    },
  };
}

const g = globalThis as Record<string, unknown>;
beforeEach(() => {
  g.HTMLVideoElement = FakeVideo;
  g.VideoFrame = FakeVideoFrame;
  FakeVideoFrame.created = [];
});
afterEach(() => {
  delete g.HTMLVideoElement;
  delete g.VideoFrame;
});

const ctx = (i: number) => ({ timestamp: 1000 + i * 33, frameIndex: i, sessionId: "s" });

describe("MediaPipeMotionTracker — one immutable frame per step", () => {
  it("passes the SAME pinned VideoFrame to pose and hands, then closes it", async () => {
    const poseCalls: unknown[] = [];
    const handCalls: unknown[] = [];
    const tracker = new MediaPipeMotionTracker({ assets: TEST_ASSETS }, {
      pose: fakeDetector<MPPoseResult>(syntheticPose(), poseCalls),
      hands: fakeDetector<MPHandResult>(handResult(syntheticHand({ x: 0.65, y: 0.58 }, "Left")), handCalls),
    });
    const raw = await tracker.processFrame(new FakeVideo() as unknown as TexImageSource, ctx(0));
    expect(FakeVideoFrame.created).toHaveLength(1);
    expect(poseCalls[0]).toBe(FakeVideoFrame.created[0]);
    expect(handCalls[0]).toBe(FakeVideoFrame.created[0]);
    expect(FakeVideoFrame.created[0].closed).toBe(true);
    expect(raw.diagnostics?.sharedImage).toBe(true);
    expect(raw.image).toEqual({ width: 1280, height: 720 });
    expect([raw.frameIndex, raw.sessionId, raw.timestamp]).toEqual([0, "s", 1000]);
  });

  it("releases the frame even when a detector throws", async () => {
    const tracker = new MediaPipeMotionTracker({ assets: TEST_ASSETS }, {
      pose: fakeDetector<MPPoseResult>(null, []),
      hands: fakeDetector<MPHandResult>(null, [], { throws: true }),
    });
    await expect(tracker.processFrame(new FakeVideo() as unknown as TexImageSource, ctx(0))).rejects.toThrow("boom");
    expect(FakeVideoFrame.created[0].closed).toBe(true);
  });

  it("falls back to the live element when VideoFrame is unavailable (reported as not shared)", async () => {
    delete g.VideoFrame;
    const calls: unknown[] = [];
    const video = new FakeVideo();
    const tracker = new MediaPipeMotionTracker({ assets: TEST_ASSETS }, {
      pose: fakeDetector<MPPoseResult>(null, calls),
      hands: fakeDetector<MPHandResult>(null, calls),
    });
    const raw = await tracker.processFrame(video as unknown as TexImageSource, ctx(0));
    expect(calls).toEqual([video, video]);
    expect(raw.diagnostics?.sharedImage).toBe(false);
  });

  it("can be disabled by option (shareFrame: false)", async () => {
    const tracker = new MediaPipeMotionTracker({ assets: TEST_ASSETS, shareFrame: false }, {
      pose: fakeDetector<MPPoseResult>(null, []),
      hands: fakeDetector<MPHandResult>(null, []),
    });
    const raw = await tracker.processFrame(new FakeVideo() as unknown as TexImageSource, ctx(0));
    expect(FakeVideoFrame.created).toHaveLength(0);
    expect(raw.diagnostics?.sharedImage).toBe(false);
  });

  it("resetSession() restarts hand tracks (new track ids, age 1)", async () => {
    const tracker = new MediaPipeMotionTracker({ assets: TEST_ASSETS }, {
      pose: fakeDetector<MPPoseResult>(null, []),
      hands: fakeDetector<MPHandResult>(handResult(syntheticHand({ x: 0.7, y: 0.5 }, "Right")), []),
    });
    const video = new FakeVideo() as unknown as TexImageSource;
    await tracker.processFrame(video, ctx(0));
    const second = await tracker.processFrame(video, ctx(1));
    expect(second.hands[0].track.trackAgeFrames).toBe(2);
    tracker.resetSession();
    const third = await tracker.processFrame(video, ctx(2));
    expect(third.hands[0].track.trackAgeFrames).toBe(1);
    expect(third.hands[0].track.trackId).not.toBe(second.hands[0].track.trackId);
  });
});
