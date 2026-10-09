/** NTU RGB+D `.skeleton` parser: strict structure, no fabrication, filename metadata. */
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { NTU_JOINT, NTU_JOINT_COUNT, NTU_JOINT_PARENTS, NTU_JOINTS } from "./ntuJoints";
import { NtuParseError, parseNtuFileName, parseNtuSkeleton } from "./ntuParser";
import { FILE, KINECT_PERSON, ntuText, repeat } from "./ntuBuilders";

const EXCERPTS = path.join(__dirname, "../fixtures/ntu-excerpts");
const real = (stem: string) => parseNtuSkeleton(readFileSync(path.join(EXCERPTS, `${stem}.skeleton`), "latin1"), `${stem}.skeleton`);

function parseError(text: string, fileName = FILE): NtuParseError {
  try {
    parseNtuSkeleton(text, fileName);
  } catch (e) {
    expect(e).toBeInstanceOf(NtuParseError);
    return e as NtuParseError;
  }
  throw new Error("expected NtuParseError");
}

const valid = ntuText(repeat(3, () => [{ id: "72057594037931101" }]));
const lines = valid.split("\r\n");

describe("NTU joint specification", () => {
  it("is the Kinect v2 order, 25 joints, explicit index table consistent with the list", () => {
    expect(NTU_JOINT_COUNT).toBe(25);
    expect(NTU_JOINTS).toHaveLength(25);
    NTU_JOINTS.forEach((name, i) => expect(NTU_JOINT[name]).toBe(i));
    expect([NTU_JOINT.SpineBase, NTU_JOINT.Head, NTU_JOINT.WristLeft, NTU_JOINT.HandLeft, NTU_JOINT.SpineShoulder, NTU_JOINT.ThumbRight])
      .toEqual([0, 3, 6, 7, 20, 24]);
  });

  it("parent table is a tree rooted at SpineBase with the Kinect bones", () => {
    expect(NTU_JOINT_PARENTS).toHaveLength(25);
    expect(NTU_JOINT_PARENTS.filter((p) => p === -1)).toEqual([-1]);
    expect(NTU_JOINT_PARENTS[NTU_JOINT.WristLeft]).toBe(NTU_JOINT.ElbowLeft);
    expect(NTU_JOINT_PARENTS[NTU_JOINT.HandLeft]).toBe(NTU_JOINT.WristLeft);
    expect(NTU_JOINT_PARENTS[NTU_JOINT.ShoulderRight]).toBe(NTU_JOINT.SpineShoulder);
    expect(NTU_JOINT_PARENTS[NTU_JOINT.HipLeft]).toBe(NTU_JOINT.SpineBase);
  });
});

describe("filename metadata", () => {
  it("parses SsssCcccPpppRrrrAaaa with or without extension", () => {
    const m = { name: "S017C003P020R002A060", setup: 17, camera: 3, performer: 20, replication: 2, action: 60 };
    expect(parseNtuFileName("S017C003P020R002A060.skeleton")).toEqual(m);
    expect(parseNtuFileName("S017C003P020R002A060")).toEqual(m);
  });

  it.each(["S01C003P020R002A060.skeleton", "s017c003p020r002a060.skeleton", "S017C003P020R002A060.txt", "dir/S017C003P020R002A060.skeleton", ""])(
    "rejects %j",
    (name) => {
      expect(() => parseNtuFileName(name)).toThrow(NtuParseError);
    },
  );
});

describe("valid sequences", () => {
  it("parses a minimal synthetic sequence exactly, keeping 64-bit body ids as strings", () => {
    const seq = parseNtuSkeleton(valid, FILE);
    expect(seq.meta.action).toBe(1);
    expect(seq.frames.map((f) => f.frameIndex)).toEqual([0, 1, 2]);
    const body = seq.frames[1].bodies[0];
    expect(body.bodyId).toBe("72057594037931101"); // as a JS number this would be ...100
    expect(body.trackingState).toBe(2);
    expect(body.joints).toHaveLength(25);
    const w = body.joints[NTU_JOINT.WristRight];
    expect([w.x, w.y, w.z]).toEqual(KINECT_PERSON.WristRight);
    expect(w.trackingState).toBe(2);
  });

  it("accepts LF-only line endings and trailing blank lines", () => {
    expect(parseNtuSkeleton(valid.replace(/\r\n/g, "\n") + "\n\n", FILE).frames).toHaveLength(3);
  });

  it("represents a frame without bodies as an empty body list (never a fabricated body)", () => {
    const seq = parseNtuSkeleton(ntuText([[{ id: "1" }], [], [{ id: "1" }]]), FILE);
    expect(seq.frames.map((f) => f.bodies.length)).toEqual([1, 0, 1]);
  });

  it("keeps the literal NaN of 2D projection fields as NaN", () => {
    const withNaN = lines.map((l, i) => (i === 4 ? l.replace("256.5 212.25", "NaN NaN") : l)).join("\r\n");
    const j = parseNtuSkeleton(withNaN, FILE).frames[0].bodies[0].joints[0];
    expect(Number.isNaN(j.depthX) && Number.isNaN(j.depthY)).toBe(true);
    expect(j.x).toBe(0);
  });

  it("parses the real excerpts (real formatting: CRLF, exponent-free floats, NaN)", () => {
    const seq = real("S001C001P002R001A031");
    expect(seq.meta).toEqual({ name: "S001C001P002R001A031", setup: 1, camera: 1, performer: 2, replication: 1, action: 31 });
    expect(seq.frames).toHaveLength(6);
    expect(seq.frames.every((f) => f.bodies.length === 2 && f.bodies.every((b) => b.joints.length === 25))).toBe(true);
  });
});

describe("malformed input is rejected explicitly", () => {
  const replaceLine = (i: number, s: string) => lines.map((l, k) => (k === i ? s : l)).join("\r\n");

  it("truncation (mid-frame, at a line boundary, frame count too large, empty file)", () => {
    expect(parseError(valid.slice(0, valid.length / 2)).kind).toMatch(/truncated|badTokenCount|badNumber/);
    expect(parseError(lines.slice(0, 40).join("\r\n") + "\r\n").kind).toBe("truncated");
    expect(parseError(replaceLine(0, "4")).kind).toBe("truncated");
    expect(parseError("").kind).toBe("truncated");
  });

  it("frame count too small leaves trailing content", () => {
    expect(parseError(replaceLine(0, "2")).kind).toBe("trailingContent");
    expect(parseError(valid + "7\r\n").kind).toBe("trailingContent");
  });

  it("enforces exactly 25 joints per body", () => {
    expect(parseError(replaceLine(3, "24")).kind).toBe("badJointCount");
    expect(parseError(replaceLine(3, "26")).kind).toBe("badJointCount");
  });

  it("enforces token counts of body and joint lines", () => {
    expect(parseError(replaceLine(2, lines[2].split(" ").slice(0, 9).join(" "))).kind).toBe("badTokenCount");
    expect(parseError(replaceLine(4, lines[4] + " 0")).kind).toBe("badTokenCount");
  });

  it("never converts malformed numbers (no Number('') = 0, no hex/Infinity/garbage)", () => {
    for (const bad of ["0.2x1", "0x10", "Infinity", "--1", "1,5", "nan"]) {
      expect(parseError(replaceLine(4, lines[4].replace(/^\S+/, bad))).kind).toBe("badNumber");
    }
    expect(parseError(replaceLine(4, lines[4].replace(/^\S+ /, " "))).kind).toBe("badTokenCount"); // empty token
    expect(parseError(replaceLine(2, lines[2].replace(/^\S+/, "7a"))).kind).toBe("badNumber"); // body id
    expect(parseError(replaceLine(1, "one")).kind).toBe("badCount");
    expect(parseError(replaceLine(1, "-1")).kind).toBe("badCount");
  });

  it("rejects unknown tracking states", () => {
    expect(parseError(replaceLine(4, lines[4].replace(/ 2$/, " 3"))).kind).toBe("badTrackingState");
    expect(parseError(replaceLine(2, lines[2].replace(/ 2$/, " 5"))).kind).toBe("badTrackingState");
  });

  it("reports the line number", () => {
    expect(parseError(replaceLine(4, lines[4].replace(/^\S+/, "bad"))).line).toBe(5);
  });

  it("rejects a bad file name before reading content", () => {
    expect(parseError(valid, "clip.skeleton").kind).toBe("badFileName");
  });
});
