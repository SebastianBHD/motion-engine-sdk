"""Read-only, strict structural parser for NTU RGB+D `.skeleton` files (Kinect v2).

Layout (verified empirically, see research/body-actions/docs/ntu-investigation-report.md):

    <frameCount>
    per frame:  <bodyCount>
      per body: <bodyID clippedEdges handLeftConfidence handLeftState handRightConfidence
                 handRightState isRestricted leanX leanY trackingState>      (10 tokens)
                <jointCount>                                                 (25)
                per joint: <x y z depthX depthY colorX colorY
                            orientationW orientationX orientationY orientationZ trackingState>  (12 tokens)

Investigation tooling only — this is NOT the NTUAdapter.
"""
import re

import numpy as np

FILENAME_RE = re.compile(r"^S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})\.skeleton$")
BODY_FIELDS = ["bodyID", "clippedEdges", "handLeftConfidence", "handLeftState", "handRightConfidence",
               "handRightState", "isRestricted", "leanX", "leanY", "trackingState"]
JOINT_FIELDS = ["x", "y", "z", "depthX", "depthY", "colorX", "colorY",
                "orientationW", "orientationX", "orientationY", "orientationZ", "trackingState"]

# Kinect v2 JointType order (0-based). NTU docs use 1-based numbers (= index + 1).
KINECT_JOINTS = [
    "SpineBase", "SpineMid", "Neck", "Head",
    "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft",
    "ShoulderRight", "ElbowRight", "WristRight", "HandRight",
    "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
    "HipRight", "KneeRight", "AnkleRight", "FootRight",
    "SpineShoulder", "HandTipLeft", "ThumbLeft", "HandTipRight", "ThumbRight",
]
KINECT_PARENTS = [-1, 0, 20, 2, 20, 4, 5, 6, 20, 8, 9, 10, 0, 12, 13, 14, 0, 16, 17, 18, 1, 7, 7, 11, 11]


class ParseError(Exception):
    def __init__(self, kind, detail):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


def parse_skeleton_text(text):
    """Strictly parse one file. Returns (frames, bodies, joints, meta):
    frames: list of body counts per frame
    bodies: list of (frame_index, body_line_tokens[10] as str, joint_count)
    joints: float64 array [n_joint_records, 12]
    meta:   dict(crlf_lines, lf_only_lines, trailing_blank_lines)
    Raises ParseError(kind, detail) on any structural problem."""
    raw_lines = text.split("\n")
    crlf = sum(1 for ln in raw_lines if ln.endswith("\r"))
    lines = [ln[:-1] if ln.endswith("\r") else ln for ln in raw_lines]
    n = len(lines)
    while n and not lines[n - 1].strip():   # trailing blank lines are end-of-file, not records
        n -= 1
    pos = 0

    def next_line(what):
        nonlocal pos
        if pos >= n:
            raise ParseError("truncated", f"EOF while reading {what} (line {pos + 1})")
        ln = lines[pos]
        pos += 1
        return ln

    def read_int(what):
        ln = next_line(what).strip()
        if not re.fullmatch(r"\d+", ln):
            raise ParseError("bad_count", f"{what} not a non-negative integer at line {pos}: {ln[:40]!r}")
        return int(ln)

    frame_count = read_int("frameCount")
    frames, bodies, joint_lines = [], [], []
    for f in range(frame_count):
        body_count = read_int(f"bodyCount of frame {f}")
        frames.append(body_count)
        for b in range(body_count):
            tokens = next_line(f"body line f{f} b{b}").split()
            if len(tokens) != 10:
                raise ParseError("bad_body_tokens", f"{len(tokens)} tokens at line {pos}")
            joint_count = read_int(f"jointCount f{f} b{b}")
            bodies.append((f, tokens, joint_count))
            for j in range(joint_count):
                ln = next_line(f"joint f{f} b{b} j{j}")
                if len(ln.split()) != 12:
                    raise ParseError("bad_joint_tokens", f"{len(ln.split())} tokens at line {pos}")
                joint_lines.append(ln)
    rest = lines[pos:]
    non_blank = [ln for ln in rest if ln.strip()]
    if non_blank:
        raise ParseError("trailing_content", f"{len(non_blank)} non-blank lines after last frame")
    try:
        joints = np.array(" ".join(joint_lines).split(), dtype=np.float64).reshape(-1, 12) if joint_lines \
            else np.zeros((0, 12))
    except ValueError as e:
        raise ParseError("bad_float", str(e)[:80])
    for _, tokens, _ in bodies:
        try:
            int(tokens[0]); [float(t) for t in tokens[1:]]
        except ValueError:
            raise ParseError("bad_body_value", " ".join(tokens)[:80])
    meta = {"crlf_lines": crlf, "lines": len(raw_lines), "trailing_blank_lines": len(rest)}
    return frames, bodies, joints, meta
