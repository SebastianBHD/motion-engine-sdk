"""Generate research/hand-gestures/training/hand_gesture_mlp_training.ipynb (Hand Gestures V1 static MLP, Google Colab).

The training code lives in research/hand-gestures/training/*.py; the notebook embeds those files VERBATIM (one %%writefile cell
each) so a fresh Colab session needs nothing but the dataset on Drive. Re-run this script after editing any of
them; research/hand-gestures/training/test_hand_mlp.py fails if the notebook is stale.

    python3 research/hand-gestures/training/build_hand_gesture_mlp_notebook.py
"""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = HERE
OUT = os.path.join(HERE, "hand_gesture_mlp_training.ipynb")
CODE_DIR = "hand_gestures_code"
MODULES = ["hand_gestures_v1_dataset.py", "hand_mlp_contract.py", "hand_mlp_normalization.py", "hand_mlp_augment.py",
           "hand_mlp_model.py", "hand_mlp_metrics.py", "hand_mlp_train.py", "hand_mlp_onnx.py"]

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# Hand Gestures V1 — static MLP (first training experiment)

**Input contract (frozen):** HaGRID → CanonicalHand2D → R1 → static **F = 92** float32 → MLP → **17 logits**.
The dataset (`hand-gestures-v1`, exported by the repository's TypeScript pipeline) is used as-is from Google Drive;
nothing is regenerated here. MLP only — no temporal models.

**Chronology (enforced by the code in `hand_mlp_train.py`):**
1. **Phase A** — train every candidate on **TRAIN** (TEST is not even loaded).
2. **Phase B** — compare candidates on **VAL** only.
3. **Phase C** — select the winner by **VAL macro-F1** (tie within 1e-4 → fewer parameters).
4. **Phase D** — freeze the winner (`winner.json` + checkpoint SHA-256).
5. **Phase E** — evaluate the frozen winner **once** on **TEST** (refused without a frozen winner, refused twice).
6. ONNX export (normalization embedded: raw F = 92 → logits) + PyTorch ↔ ONNX Runtime parity.

Runtime → **Change runtime type → GPU**, then **Runtime → Run all**. Everything persistent goes to
`/content/drive/MyDrive/puppet-ml/`."""),
    md("## 1. Environment"),
    code("""import os, sys, platform, importlib.util, subprocess
IN_COLAB = "google.colab" in sys.modules
import torch
print("Python :", platform.python_version())
print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("Colab  :", IN_COLAB)"""),
    md("## 2. Configuration\nThe only cell you normally edit. Dataset constants (17 classes, F = 92, selection `default-v1`) are frozen by the artifact."),
    code("""DRIVE_ROOT = "/content/drive/MyDrive/puppet-ml"
DATASET_DIR = DRIVE_ROOT + "/hand-gestures-v1"          # uploaded artifact (artifact.json, features/, manifest/, selections/)
OUTPUT_ROOT = DATASET_DIR + "/models"                   # experiments go to OUTPUT_ROOT/<EXPERIMENT_NAME>[-N]
EXPERIMENT_NAME = "mlp-v1"
SEED = 20261004
CANDIDATE_NAMES = ["small", "medium", "large"]          # see hand_mlp_model.CANDIDATES
AUGMENTATIONS = ["none", "conservative"]                # see hand_mlp_augment.AUGMENTATION_PRESETS
MAX_EPOCHS = 60
BATCH_SIZE = 1024
CLASS_WEIGHTS = "sqrt_inverse_frequency"                # or "none" (plain cross-entropy)
DEVICE = "auto"
VERIFY_CHECKSUMS = True
COPY_TO_LOCAL = True                                    # copy the dataset to local disk first (faster than Drive)
RUN_FINAL_TEST = True                                   # Phase E (only after the winner is frozen)
RUN_ONNX_EXPORT = True"""),
    md("## 3. Mount Google Drive and locate the dataset"),
    code("""if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
REQUIRED = ["artifact.json", "features/train.npz", "features/val.npz", "features/test.npz",
            "manifest/train.jsonl.gz", "manifest/val.jsonl.gz", "manifest/test.jsonl.gz", "selections/default-v1.npz"]
missing = [f for f in REQUIRED if not os.path.exists(os.path.join(DATASET_DIR, f))]
if missing:
    raise FileNotFoundError(f"dataset incomplete under {DATASET_DIR}: missing {missing}")
DATA_DIR = DATASET_DIR
if COPY_TO_LOCAL and IN_COLAB:
    import shutil
    DATA_DIR = "/content/hand-gestures-v1"
    if not os.path.exists(os.path.join(DATA_DIR, "artifact.json")):
        shutil.copytree(DATASET_DIR, DATA_DIR, ignore=shutil.ignore_patterns("models"))
print("dataset:", DATA_DIR)"""),
    md("## 4. Dependencies\nOnly `onnx` / `onnxruntime` may be missing in Colab (needed for the export); nothing else is installed."),
    code("""missing = [m for m in ("onnx", "onnxruntime") if importlib.util.find_spec(m) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
print("onnx / onnxruntime available")"""),
    md("## 5. Training code (embedded verbatim from `research/hand-gestures/training/`)"),
    code(f'os.makedirs("{CODE_DIR}", exist_ok=True)\nsys.path.insert(0, os.path.abspath("{CODE_DIR}"))'),
]
for mod in MODULES:
    with open(os.path.join(SRC, mod), encoding="utf-8") as fh:
        cells.append(code(f"%%writefile {CODE_DIR}/{mod}\n" + fh.read()))
cells += [
    md("## 6. Imports, device, seeds, environment"),
    code("""import json, numpy as np
import hand_gestures_v1_dataset as hg
import hand_mlp_contract as C, hand_mlp_train as T, hand_mlp_metrics as M, hand_mlp_normalization as N, hand_mlp_augment as A
from hand_mlp_model import CANDIDATES
f4 = lambda v: f"{v:7.4f}" if v is not None else "    n/a"   # None = class group absent from this split
pct = lambda v: f"{v:.3%}" if v is not None else "n/a"
device = T.select_device(DEVICE)
T.set_seed(SEED)
ENV = T.environment_info(device)
print(json.dumps(ENV, indent=1))"""),
    md("## 7. Dataset verification and summary (TRAIN + VAL only — TEST is not loaded until Phase E)"),
    code("""if VERIFY_CHECKSUMS:
    hg.verify_checksums(DATA_DIR)
DATASET = T.dataset_identity(DATA_DIR)                 # also checks the class / feature contract
print(json.dumps({k: v for k, v in DATASET.items() if k != "totals"}, indent=1))
data = T.load_train_val(DATA_DIR)
for split in ("train", "val"):
    expected = DATASET["totals"][split]["selected"]
    got = len(data[split]["y"])
    assert got == expected, f"{split}: {got} rows, artifact says {expected}"
    print(f"{split}: X {data[split]['X'].shape} {data[split]['X'].dtype}, y {data[split]['y'].shape} {data[split]['y'].dtype}")
counts = {s: T.class_counts(data[s]["y"]) for s in ("train", "val")}
print(f"\\n{'id':>2} {'class':14s} {'train':>8s} {'val':>7s}")
for i, name in enumerate(C.CLASS_NAMES):
    print(f"{i:2d} {name:14s} {counts['train'][i]:8d} {counts['val'][i]:7d}")
for s in ("train", "val"):
    p = data[s]["provenance"]; h = data[s]["hand_count"]
    print(f"{s}: gesture {int((p == 0).sum())}, dedicated no_gesture {int((p == 1).sum())}, secondary no_gesture {int((p == 2).sum())}, two-hand rows {int((h == 2).sum())}")"""),
    md("""## 8. Feature normalization (TRAIN statistics only)
Mask-gated standardization: the three masks (42, 85, 91) are untouched; each continuous column is standardized with
mean / std computed over training rows where **its** hand / pair is present, and absent values stay exactly 0.
The parameters are stored in every checkpoint and embedded in the ONNX graph."""),
    code("""STATS = N.fit_normalization(data["train"]["X"])
mean, std, count = np.array(STATS["mean"]), np.array(STATS["std"]), np.array(STATS["count"])
names = json.load(open(os.path.join(DATA_DIR, "artifact.json")))["contracts"]["features"]["names"]
for (start, end, mask), label in zip(C.GATED_GROUPS, ("slot A", "slot B", "pair")):
    print(f"{label:6s} cols {start}-{end - 1}: {count[start]} train rows present; mean ∈ [{mean[start:end].min():+.3f}, {mean[start:end].max():+.3f}], std ∈ [{std[start:end].min():.3f}, {std[start:end].max():.3f}]")
print("std floored to 1 (constant on TRAIN):", [names[i] for i in range(92) if STATS['std'][i] == 1.0 and i not in C.MASK_COLUMNS])
Z = N.apply_normalization_np(data["train"]["X"][:5000], STATS)
assert np.array_equal(Z[:, list(C.MASK_COLUMNS)], data["train"]["X"][:5000][:, list(C.MASK_COLUMNS)])
print("masks unchanged after normalization ✓")"""),
    md("## 9. Loss / class imbalance (TRAIN counts)"),
    code("""c = counts["train"]
print(f"largest / smallest class: {C.CLASS_NAMES[c.argmax()]} {c.max()} / {C.CLASS_NAMES[c.argmin()]} {c.min()} = {c.max() / c.min():.2f}×")
CFG = json.loads(json.dumps(T.DEFAULT_TRAIN_CONFIG))
CFG.update({"seed": SEED, "max_epochs": MAX_EPOCHS, "batch_size": BATCH_SIZE})
CFG["loss"]["class_weights"] = CLASS_WEIGHTS
W = T.class_weights(data["train"]["y"], CFG["loss"])
if W is None:
    print("plain cross-entropy (no class weights)")
else:
    print("bounded sqrt-inverse-frequency class weights (TRAIN only; clip", CFG["loss"]["clip"], "; train-weighted mean 1):")
    for i, name in enumerate(C.CLASS_NAMES):
        print(f"  {name:14s} {W[i]:.3f}")"""),
    md("## 10. Experiment folder (never overwritten)"),
    code("""EXP_DIR = T.new_experiment_dir(OUTPUT_ROOT, EXPERIMENT_NAME)
T.write_json(os.path.join(EXP_DIR, "config.json"), {"train": CFG, "candidates": {n: CANDIDATES[n] for n in CANDIDATE_NAMES},
             "augmentations": {a: A.describe(A.AUGMENTATION_PRESETS[a]) for a in AUGMENTATIONS}, "dataset": DATASET, "environment": ENV,
             "normalization": STATS})
print("experiment:", EXP_DIR)"""),
    md("## 11. PHASE A — train candidates on TRAIN (VAL evaluated every epoch)\nCapacity × augmentation; identical recipe, seed and data order for every candidate."),
    code("""results = []
for cand in CANDIDATE_NAMES:
    for augmentation in AUGMENTATIONS:
        name = f"{cand}-{augmentation}"
        r = T.train_candidate(name, CANDIDATES[cand], augmentation, data, STATS, CFG, device)
        cdir = os.path.join(EXP_DIR, "candidates", name); os.makedirs(cdir, exist_ok=True)
        r["checkpoint"] = os.path.join(cdir, "best.pth")
        torch.save(T.checkpoint_dict(r, STATS, CFG, DATASET, ENV), r["checkpoint"])
        T.write_json(os.path.join(cdir, "history.json"), r["history"])
        T.write_json(os.path.join(cdir, "val_metrics.json"), r["val"])
        results.append(r)
        print(f"==> {name}: best VAL macro-F1 {r['val']['macroF1']:.4f} at epoch {r['best_epoch']} ({r['params']} params)\\n")"""),
    md("## 12. PHASE B — compare candidates on VAL only"),
    code("""print(f"{'candidate':24s} {'params':>8s} {'epoch':>5s} {'loss':>7s} {'acc':>7s} {'macroP':>7s} {'macroR':>7s} {'macroF1':>7s} {'1-hand':>7s} {'2-hand':>7s}")
for r in sorted(results, key=lambda r: -r["val"]["macroF1"]):
    v = r["val"]
    print(f"{r['name']:24s} {r['params']:8d} {r['best_epoch']:5d} {f4(v['loss'])} {f4(v['accuracy'])} {f4(v['macroPrecision'])} {f4(v['macroRecall'])} {f4(v['macroF1'])} {f4(v['groups']['oneHand']['macroF1'])} {f4(v['groups']['twoHand']['macroF1'])}")
print("\\nVAL per-class F1:")
print(f"{'class':14s} " + " ".join(f"{r['name'][:12]:>12s}" for r in results))
for name in C.CLASS_NAMES:
    print(f"{name:14s} " + " ".join(f"{r['val']['perClass'][name]['f1']:12.3f}" for r in results))
T.write_json(os.path.join(EXP_DIR, "val_comparison.json"), [{k: r[k] for k in ("name", "model_config", "augmentation", "params", "best_epoch", "val")} for r in results])
try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r in results:
        e = [h["epoch"] for h in r["history"]]
        ax[0].plot(e, [h["train_loss"] for h in r["history"]], label=r["name"])
        ax[1].plot(e, [h["val_macro_f1"] for h in r["history"]], label=r["name"])
    ax[0].set_title("train loss"); ax[1].set_title("VAL macro-F1"); ax[1].legend(fontsize=7)
    fig.savefig(os.path.join(EXP_DIR, "curves.png"), dpi=120); plt.show()
except ImportError:
    print("matplotlib not available: curves skipped")"""),
    md("## 13. PHASE C — select the winner (VAL macro-F1) and inspect it on VAL"),
    code("""winner = T.select_winner(results)
v = winner["val"]
print(f"WINNER: {winner['name']} — VAL macro-F1 {v['macroF1']:.4f}\\n")
print(M.format_summary(v, "VAL (winner)"))
print("\\nnamed confusions (VAL):")
for x in v["namedConfusions"]:
    print("  ", x)
print("\\nlargest off-diagonal confusions (VAL):")
for x in v["topConfusions"]:
    print(f"   {x['true']:>13s} → {x['pred']:<13s} {x['count']:6d}  ({pct(x['rateOfTrue'])} of true)")
ng = v["noGesture"]
print(f"\\nno_gesture (VAL): FP rate {pct(ng['falsePositiveRate'])} (no_gesture → gesture), FN rate {pct(ng['falseNegativeRate'])} (gesture → no_gesture)")
print("  absorbed by:", list(ng["absorbedBy"].items())[:5])
print("  rejected as no_gesture:", list(ng["rejectedAsNoGesture"].items())[:5])
val_logits = T.predict_logits(winner["model"], data["val"]["X"], CFG["eval_batch_size"], device)
print("  per provenance:", T.per_provenance_report(data["val"]["y"], val_logits.argmax(1), data["val"]["provenance"]))"""),
    md("## 14. PHASE D — freeze the winner"),
    code("""import shutil
BEST = os.path.join(EXP_DIR, "best_mlp.pth")
shutil.copyfile(winner["checkpoint"], BEST)
FROZEN = T.freeze_winner(EXP_DIR, winner, BEST)
print(json.dumps(FROZEN, indent=1))"""),
    md("## 15. PHASE E — FINAL TEST (once, frozen winner only)"),
    code("""if not RUN_FINAL_TEST:
    print("[SKIP] final test")
    TEST = None
else:
    TEST, test_logits, test_data = T.final_test(EXP_DIR, DATA_DIR, device, CFG["eval_batch_size"])
    print(M.format_summary(TEST, "TEST (frozen winner)"))
    print("\\nnamed confusions (TEST):")
    for x in TEST["namedConfusions"]:
        print("  ", x)
    print("\\nlargest off-diagonal confusions (TEST):")
    for x in TEST["topConfusions"]:
        print(f"   {x['true']:>13s} → {x['pred']:<13s} {x['count']:6d}  ({pct(x['rateOfTrue'])} of true)")
    ng = TEST["noGesture"]
    print(f"\\nno_gesture (TEST): FP rate {pct(ng['falsePositiveRate'])}, FN rate {pct(ng['falseNegativeRate'])}")
    print("  absorbed by:", list(ng["absorbedBy"].items())[:5])
    print("  rejected as no_gesture:", list(ng["rejectedAsNoGesture"].items())[:5])
    print("  per provenance:", T.per_provenance_report(test_data["y"], test_logits.argmax(1), test_data["provenance"]))"""),
    md("## 16. ONNX export + parity (raw F = 92 → normalization → MLP → logits)\nParity rows come from VAL (one-hand gestures, two-hand gestures, no_gesture)."),
    code("""if not RUN_ONNX_EXPORT:
    print("[SKIP] ONNX export")
else:
    import hand_mlp_onnx as O
    Xp, groups = O.parity_samples(data["val"]["X"], data["val"]["y"], data["val"]["hand_count"], per_group=500, seed=SEED)
    onnx_path, META = O.export_with_parity(BEST, os.path.join(EXP_DIR, "export"), Xp, groups, test_metrics=TEST)
    print(onnx_path)
    print(json.dumps(META["parity"], indent=1))"""),
    md("## 17. Summary saved to Drive"),
    code("""summary = {"experiment": EXP_DIR, "winner": FROZEN, "val": winner["val"], "test": TEST, "dataset": DATASET, "environment": ENV, "config": CFG}
T.write_json(os.path.join(EXP_DIR, "summary.json"), summary)
for root, _, files in os.walk(EXP_DIR):
    for f in sorted(files):
        p = os.path.join(root, f); print(f"{os.path.relpath(p, EXP_DIR):55s} {os.path.getsize(p) / 1024:9.1f} KiB")"""),
    md("""## 18. Known open question (not solved here)
Training rows of single-hand classes contain only the gesture hand (slot A; slot B and pair zero), while a live
frame may contain two valid hands during a single-hand gesture. How runtime frames are routed to this model (e.g. one
call per hand plus the two-hand frame) will be decided after this offline baseline. No browser integration yet."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
})
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
