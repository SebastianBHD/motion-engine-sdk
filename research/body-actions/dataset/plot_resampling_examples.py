"""Body Actions V1 design §4 — what complete-sequence resampling does to REAL recordings (illustration).

For short (~43 frames) and long (~110 frames) single-body recordings of the same action, plots the right
wrist height relative to the shoulder centre (Kinect y, meters) against
  (1) source time (s),
  (2) complete-sequence resampled index (T=30: every recording stretched/squeezed to 30 steps),
  (3) a fixed 2 s window at 15 Hz (T=30, stride 2) — centre crop, or masked padding when shorter.
Dev tooling (matplotlib); raw parsing via research/body-actions/ntu/ntu_format.py (single-body files only).

Usage: python3 research/body-actions/dataset/plot_resampling_examples.py [nturgb+d_skeletons] [outDir]
"""
import gzip
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../ntu"))
from ntu_format import parse_skeleton_text  # noqa: E402

DATA = sys.argv[1] if len(sys.argv) > 1 else "nturgb+d_skeletons"
OUT = sys.argv[2] if len(sys.argv) > 2 else "tmp/ntu_investigation/body_actions/visual"
ROWS = [json.loads(l) for l in gzip.open("tmp/ntu_investigation/body_actions/recordings.jsonl.gz", "rt")]
ACTIONS = {23: "hand waving", 10: "clapping", 8: "sit down", 27: "jump up"}
WR, SL, SR, HL, HR = 10, 4, 8, 12, 16  # Kinect WristRight, shoulders, hips


def pick(action, frames):
    c = [r for r in ROWS if r["A"] == action and r["status"] == "selected" and r["missing"] == 0 and r["C"] in (2, 3)
         and ((r["C"], r["R"]) in ((2, 2), (3, 1)))]  # frontal views
    return min(c, key=lambda r: (abs(r["frames"] - frames), r["name"]))


def signal(name, action):
    f, b, j, _ = parse_skeleton_text(open(os.path.join(DATA, name + ".skeleton")).read())
    B = j.reshape(len(b), 25, 12)[:, :, :3]
    if action in (8, 27):  # whole-body actions: hip-centre height
        return (B[:, HL, 1] + B[:, HR, 1]) / 2 - np.median((B[:, HL, 1] + B[:, HR, 1]) / 2)
    return B[:, WR, 1] - (B[:, SL, 1] + B[:, SR, 1]) / 2


os.makedirs(OUT, exist_ok=True)
fig, axes = plt.subplots(len(ACTIONS), 3, figsize=(15, 3.2 * len(ACTIONS)))
lines = []
for row, (a, label) in enumerate(ACTIONS.items()):
    for target, style in ((43, "#1f77b4"), (110, "#d62728")):
        r = pick(a, target)
        y = signal(r["name"], a)
        n = len(y)
        t = np.arange(n) / 30
        axes[row, 0].plot(t, y, color=style, label=f"{r['name']} ({n} fr, {n / 30:.1f} s)")
        grid = np.linspace(0, n - 1, 30)
        axes[row, 1].plot(np.arange(30), np.interp(grid, np.arange(n), y), "o-", ms=3, color=style)
        span = 59
        if n >= span:
            s0 = (n - span) // 2
            idx = np.arange(s0, s0 + span, 2)
            axes[row, 2].plot(np.arange(30), y[idx], "o-", ms=3, color=style)
            note = f"centre crop frames {s0}–{s0 + span - 1} ({100 * span / n:.0f}% of the action)"
        else:
            k = (n + 1) // 2
            axes[row, 2].plot(np.arange(k), y[0:n:2], "o-", ms=3, color=style)
            axes[row, 2].axvspan(k - 0.5, 29.5, color=style, alpha=0.08)
            note = f"{k} real steps + {30 - k} masked padding steps"
        lines.append(f"A{a:03d} {r['name']}: {n} frames = {n / 30:.2f} s → resampled step = {(n - 1) / 29 / 30 * 1000:.0f} ms; fixed window: {note}")
    axes[row, 0].set_title(f"A{a:03d} {label}: source (time, s)", fontsize=9)
    axes[row, 1].set_title("complete-sequence resampled to T=30 (duration & speed erased)", fontsize=9)
    axes[row, 2].set_title("fixed 2 s window, T=30 @ 15 Hz (duration kept; shaded = padding)", fontsize=9)
    axes[row, 0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "resampling_examples.png"), dpi=75)
print("\n".join(lines))
