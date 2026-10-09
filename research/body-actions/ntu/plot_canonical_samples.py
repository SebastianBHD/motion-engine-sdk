"""Visual sanity check, step 2: draw the adapter's CanonicalBody output (canonical axes).

Per sequence one PNG: a strip of frames seen FROM THE CAMERA (canonical X right = performer's
anatomical left, Y up) and FROM THE SIDE (canonical Z toward the camera → right), with LEFT
limbs blue and RIGHT limbs red; plus shoulderCenter / wrist / ankle trajectories over time.
Dev tooling only (matplotlib is not a project dependency).

Usage: python3 research/body-actions/ntu/plot_canonical_samples.py [tmp/ntu_investigation/visual]
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DIR = sys.argv[1] if len(sys.argv) > 1 else "tmp/ntu_investigation/visual"
data = json.load(open(os.path.join(DIR, "samples.json")))
NAMES = data["joints"]
PARENTS = data["parents"]
J = {n: i for i, n in enumerate(NAMES)}
LEFT, RIGHT = "#1f5fd6", "#d62728"


def side_color(i):
    n = NAMES[i]
    return LEFT if n.startswith("left") else RIGHT if n.startswith("right") else "#333333"


def draw(ax, joints, axes):
    a, b = axes
    for i, p in enumerate(PARENTS):
        if p < 0 or joints[i] is None or joints[p] is None:
            continue
        ax.plot([joints[p][a], joints[i][a]], [joints[p][b], joints[i][b]], color=side_color(i), lw=2)
    for i, q in enumerate(joints):
        if q is not None:
            ax.plot(q[a], q[b], "o", ms=3.5 if q[3] == 1 else 5, mfc=side_color(i) if q[3] == 1 else "white", mec=side_color(i))
    h = joints[J["head"]]
    if h is not None:
        ax.annotate("head", (h[a], h[b]), fontsize=6, xytext=(3, 3), textcoords="offset points")


for seq in data["sequences"]:
    frames = [f for f in seq["frames"] if f["j"] is not None]
    if not frames:
        print(seq["stem"], seq["status"], "— nothing to draw")
        continue
    n = 6
    pick = [frames[round(k * (len(frames) - 1) / (n - 1))] for k in range(n)]
    if "glitch" in seq["note"]:
        pick = [f for f in frames if 36 <= f["i"] <= 41]
    fig = plt.figure(figsize=(16, 9.5))
    allpts = [q for f in frames for q in f["j"] if q is not None]
    xs, ys, zs = [q[0] for q in allpts], [q[1] for q in allpts], [q[2] for q in allpts]
    pad = 0.15
    for k, f in enumerate(pick):
        ax = fig.add_subplot(3, n, k + 1)
        draw(ax, f["j"], (0, 1))
        ax.set_xlim(min(xs) - pad, max(xs) + pad), ax.set_ylim(min(ys) - pad, max(ys) + pad), ax.set_aspect("equal")
        ax.set_title(f"frame {f['i']}  (camera view)", fontsize=8)
        ax.set_xlabel("canonical X → (perf. LEFT)", fontsize=7)
        ax2 = fig.add_subplot(3, n, n + k + 1)
        draw(ax2, f["j"], (2, 1))
        ax2.set_xlim(min(zs) - pad, max(zs) + pad), ax2.set_ylim(min(ys) - pad, max(ys) + pad), ax2.set_aspect("equal")
        ax2.set_title(f"frame {f['i']}  (side view)", fontsize=8)
        ax2.set_xlabel("canonical Z → (toward camera)", fontsize=7)
    ax = fig.add_subplot(3, 1, 3)
    for name, style in [("shoulderCenter", "k"), ("leftWrist", LEFT), ("rightWrist", RIGHT)]:
        t = [f["i"] for f in frames if f["j"][J[name]] is not None]
        ax.plot(t, [f["j"][J[name]][1] for f in frames if f["j"][J[name]] is not None], color=style, label=f"{name} y")
    for name, style in [("leftAnkle", LEFT), ("rightAnkle", RIGHT)]:
        t = [f["i"] for f in frames if f["j"][J[name]] is not None]
        ax.plot(t, [f["j"][J[name]][2] for f in frames if f["j"][J[name]] is not None], "--", color=style, label=f"{name} z")
    missing = [f["i"] for f in seq["frames"] if f["j"] is None]
    for m in missing:
        ax.axvspan(m - 0.5, m + 0.5, color="#bbbbbb", alpha=0.5)
    ax.set_xlabel("source frame index (grey = missing)"), ax.set_ylabel("m (camera origin)"), ax.legend(fontsize=7, ncol=5)
    cands = ", ".join(f"{c['bodyId'][-4:]}: h={c['height']} a={c['aspect']}{' person-like' if c['personLike'] else ''}"
                      for c in seq["selection"]["candidates"])
    fig.suptitle(f"{seq['stem']} — {seq['note']}\nselected …{seq['selection']['bodyId'][-4:]} ({seq['selection']['basis']}); "
                 f"tracks: {cands}.  LEFT limbs blue, RIGHT red; hollow = Inferred", fontsize=9)
    fig.tight_layout()
    out = os.path.join(DIR, f"{seq['stem']}.png")
    fig.savefig(out, dpi=80)
    plt.close(fig)
    print("wrote", out)
