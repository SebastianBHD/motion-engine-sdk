"""Body Actions V1 — temporal window policy (the single reference implementation).

A window is 30 timesteps at stride 2 over the 30 Hz source (15 Hz model rate, 2 s of history, 59-frame span).
It is represented as a PLAN: 30 entries, oldest first, each a SOURCE FRAME INDEX of the recording or None
(missing). A plan never contains coordinates: it can only select real frames or mark a timestep missing,
so no pose can be fabricated, repeated or interpolated by this module. Tensors are built later from the
selected frames by Preprocessing V1 (masked timesteps stay 0 with mask 0).

Evaluation (validation / test) — deterministic:
    windows END at source frames N−1, N−1−5, N−1−10, … while the window fits entirely in the recording;
    a recording shorter than 59 frames gets ONE window ending at its last frame (earlier steps missing).
    Rationale: a live window always ends "now", so end-alignment is the live-compatible rule.

Training — randomized so that missingness carries no class information (see research/body-actions/docs/body-actions-v1.md):
    1. recording-balanced: every draw picks a recording uniformly (the recording, not its window count,
       is the sampling unit);
    2. a visible length V ~ Uniform{15 … 30} is drawn INDEPENDENTLY of the class;
    3. if the recording cannot show V real steps, the draw is re-assigned to a uniformly chosen recording
       of the SAME class that can (class frequencies unchanged; the visible length stays class-independent);
    4. a random stride phase, a random crop of V consecutive steps inside the recording, and a random
       placement of that block inside the 30 steps (the rest missing);
    5. the plan must be usable under Preprocessing V1 (≥ 15 steps with a shoulder-scale sample); otherwise
       the draw is repeated.

Usability mirrors Preprocessing V1 exactly for T = 30: a window is usable ⇔ at least ceil(0.5 · 30) = 15
of its timesteps have a scale sample. `frame_flags` per recording: "0" missing, "1" observed without,
"2" observed with a scale sample (exported by research/body-actions/dataset/export-frame-flags.ts).
"""
import math

T = 30
STRIDE = 2
SPAN = (T - 1) * STRIDE + 1          # 59 source frames
EVAL_HOP = 5                          # source frames between evaluation windows
MIN_SCALE_STEPS = math.ceil(0.5 * T)  # Preprocessing V1 MIN_SCALE_SAMPLE_FRACTION = 0.5
MIN_VISIBLE = MIN_SCALE_STEPS         # fewer visible steps can never be usable
MAX_DRAWS = 64


# ---- deterministic evaluation windows ------------------------------------------------------------
def plan_ending_at(end):
    """30 source indices ending at `end` (oldest first); indices < 0 are missing (None)."""
    return [k if k >= 0 else None for k in (end - (T - 1 - i) * STRIDE for i in range(T))]


def eval_window_ends(n_frames):
    if n_frames < SPAN:
        return [n_frames - 1]
    return list(range(n_frames - 1, SPAN - 2, -EVAL_HOP))


def eval_plans(n_frames):
    return [plan_ending_at(e) for e in eval_window_ends(n_frames)]


# ---- usability (Preprocessing V1 scale rule for T = 30) -----------------------------------------
def scale_steps(plan, flags):
    return sum(1 for k in plan if k is not None and flags[k] == "2")


def is_usable(plan, flags):
    return scale_steps(plan, flags) >= MIN_SCALE_STEPS


def usable_eval_plans(flags):
    return [p for p in eval_plans(len(flags)) if is_usable(p, flags)]


# ---- training ------------------------------------------------------------------------------------
def capacity(n_frames):
    """Most real steps a window can show from a recording of n_frames (best stride phase)."""
    return min(T, (n_frames + 1) // 2)


def random_plan(rng, n_frames, visible):
    """`visible` consecutive real steps (random phase and crop) placed at a random offset; rest missing."""
    phase = rng.randrange(STRIDE) if n_frames >= 2 * visible else 0
    steps = list(range(phase, n_frames, STRIDE))
    if len(steps) < visible:
        raise ValueError("recording too short for the requested visible length")
    start = rng.randrange(len(steps) - visible + 1)
    block = steps[start:start + visible]
    offset = rng.randrange(T - visible + 1)
    return [None] * offset + block + [None] * (T - visible - offset)


class RecordingBalancedSampler:
    """Training draws: (recording index, plan). `recordings` = list of dicts with 'label' and 'flags'.

    Deterministic for a given seed (uses only the provided random.Random)."""

    def __init__(self, recordings, rng):
        self.recordings = recordings
        self.rng = rng
        self.by_label_capacity = {}
        for i, r in enumerate(recordings):
            for v in range(MIN_VISIBLE, capacity(len(r["flags"])) + 1):
                self.by_label_capacity.setdefault((r["label"], v), []).append(i)
        labels = {r["label"] for r in recordings}
        missing = [(c, v) for c in labels for v in range(MIN_VISIBLE, T + 1) if (c, v) not in self.by_label_capacity]
        if missing:
            raise ValueError(f"some class cannot realize some visible length: {missing[:5]}")

    def draw(self):
        rng = self.rng
        for _ in range(MAX_DRAWS):
            i = rng.randrange(len(self.recordings))                       # 1. recording-balanced
            visible = rng.randint(MIN_VISIBLE, T)                          # 2. class-independent length
            if capacity(len(self.recordings[i]["flags"])) < visible:      # 3. same-class re-assignment
                i = rng.choice(self.by_label_capacity[(self.recordings[i]["label"], visible)])
            flags = self.recordings[i]["flags"]
            plan = random_plan(rng, len(flags), visible)                  # 4. phase, crop, placement
            if is_usable(plan, flags):                                     # 5. Preprocessing V1 usable
                return i, plan
        raise RuntimeError("no usable training window found")
