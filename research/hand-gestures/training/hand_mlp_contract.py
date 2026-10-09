"""Hand Gestures V1 static MLP — frozen input/output contract (mirrors src/perception/handGestures/model/contract.ts and the F = 92
layout of src/perception/handGestures/model/hand2DFeatures.ts). `check_artifact_contract` verifies these constants against the
dataset's artifact.json, so a drift fails loudly instead of training on mis-labelled columns.
"""

CLASS_NAMES = (
    "no_gesture", "like", "dislike", "fist", "palm", "peace", "ok", "point", "middle_finger",
    "rock", "call", "one", "four", "grip", "hand_heart", "take_picture", "timeout",
)
NUM_CLASSES = 17
NO_GESTURE_ID = 0
ONE_HAND_IDS = tuple(range(0, 14))      # no_gesture + the 13 single-hand gestures
TWO_HAND_IDS = (14, 15, 16)
GESTURE_IDS = tuple(range(1, 17))
CLASSES_VERSION = 1

FEATURE_SIZE = 92
SLOT_SIZE = 43
SHAPE_SIZE = 40          # 20 non-wrist joints × (x, y), palm frame
SLOT_A = 0
SLOT_B = 43
PAIR = 86
MASK_A = SLOT_A + 42
MASK_B = SLOT_B + 42
MASK_PAIR = PAIR + 5
MASK_COLUMNS = (MASK_A, MASK_B, MASK_PAIR)

# (first column, end column exclusive, gating mask column) of each continuous group.
GATED_GROUPS = (
    (SLOT_A, SLOT_A + 42, MASK_A),    # slot A shape + orientation
    (SLOT_B, SLOT_B + 42, MASK_B),    # slot B shape + orientation
    (PAIR, PAIR + 5, MASK_PAIR),      # relWrist x, y, logScaleRatio, relOrient cos, sin
)

EXPECTED_CONTRACTS = {"classesVersion": 1, "hand2DSchemaVersion": 1, "hand2DPreprocessingVersion": 1, "handGestureFeaturesVersion": 1}


def check_artifact_contract(artifact):
    """Raise ValueError listing every mismatch between artifact.json and this module."""
    problems = []
    c = artifact.get("contracts", {})
    for k, v in EXPECTED_CONTRACTS.items():
        if c.get(k) != v:
            problems.append(f"contracts.{k} = {c.get(k)!r} ≠ {v!r}")
    f = c.get("features", {})
    if f.get("size") != FEATURE_SIZE or f.get("dtype") != "float32":
        problems.append("features size/dtype")
    lay = f.get("layout", {})
    expect = {("slotA", "offset"): SLOT_A, ("slotA", "mask"): MASK_A, ("slotB", "offset"): SLOT_B, ("slotB", "mask"): MASK_B,
              ("pair", "offset"): PAIR, ("pair", "mask"): MASK_PAIR}
    for (block, key), v in expect.items():
        if lay.get(block, {}).get(key) != v:
            problems.append(f"layout.{block}.{key}")
    names = f.get("names", [])
    if len(names) != FEATURE_SIZE or names[MASK_A] != "A.mask" or names[MASK_B] != "B.mask" or names[MASK_PAIR] != "pair.mask":
        problems.append("feature names")
    classes = [k.get("name") for k in artifact.get("policy", {}).get("classes", [])]
    if tuple(classes) != CLASS_NAMES:
        problems.append(f"class names {classes}")
    if problems:
        raise ValueError("artifact contract mismatch: " + "; ".join(problems))
    return True
