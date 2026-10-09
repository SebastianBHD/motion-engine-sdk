"""Classification metrics for Hand Gestures V1 (NumPy only; class ids 0..16, 0 = no_gesture).

`classification_report(y_true, y_pred)` returns JSON-serializable metrics:
  accuracy, macro precision / recall / F1 over all 17 classes (classes absent from y_true AND y_pred are reported
  with support 0 and excluded from macro averages), per-class P / R / F1 / support, the confusion matrix
  (rows = true, cols = predicted), group macros (oneHand = ids 0..13 INCLUDING no_gesture, oneHandGestures = 1..13,
  twoHand = 14..16, gestures = 1..16 — each a macro over that group's per-class metrics, computed on the full
  17-way prediction, so a confusion with a class outside the group still counts as an error), the named confusion
  pairs, the largest off-diagonal confusions, and a no_gesture analysis (no_gesture → gesture false positives,
  gesture → no_gesture false negatives).
"""
import numpy as np

from hand_mlp_contract import CLASS_NAMES, GESTURE_IDS, NO_GESTURE_ID, NUM_CLASSES, ONE_HAND_IDS, TWO_HAND_IDS

NAMED_PAIRS = (("like", "dislike"), ("palm", "four"), ("fist", "grip"), ("one", "point"),
               ("hand_heart", "take_picture"), ("take_picture", "timeout"))


def confusion_matrix(y_true, y_pred, k=NUM_CLASSES):
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)), 1)
    return cm


def _per_class(cm):
    tp = np.diag(cm).astype(np.float64)
    pred = cm.sum(axis=0).astype(np.float64)
    true = cm.sum(axis=1).astype(np.float64)
    precision = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    recall = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    present = (true + pred) > 0
    return precision, recall, f1, true.astype(np.int64), present


def _macro(values, present, ids):
    ids = [i for i in ids if present[i]]
    return float(np.mean([values[i] for i in ids])) if ids else None


def classification_report(y_true, y_pred, top_k=10):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = confusion_matrix(y_true, y_pred)
    p, r, f, support, present = _per_class(cm)
    all_ids = range(NUM_CLASSES)
    groups = {"oneHand": ONE_HAND_IDS, "oneHandGestures": tuple(range(1, 14)), "twoHand": TWO_HAND_IDS, "gestures": GESTURE_IDS}
    report = {
        "n": int(y_true.size),
        "accuracy": float((y_true == y_pred).mean()) if y_true.size else None,
        "macroPrecision": _macro(p, present, all_ids),
        "macroRecall": _macro(r, present, all_ids),
        "macroF1": _macro(f, present, all_ids),
        "perClass": {CLASS_NAMES[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(support[i])} for i in all_ids},
        "groups": {g: {"macroPrecision": _macro(p, present, ids), "macroRecall": _macro(r, present, ids), "macroF1": _macro(f, present, ids)} for g, ids in groups.items()},
        "confusionMatrix": cm.tolist(),
    }
    idx = {n: i for i, n in enumerate(CLASS_NAMES)}
    rate = lambda a, b: float(cm[a, b] / support[a]) if support[a] else None  # noqa: E731
    report["namedConfusions"] = [{"pair": [x, y], f"{x}->{y}": int(cm[idx[x], idx[y]]), f"{y}->{x}": int(cm[idx[y], idx[x]]),
                                  f"{x}->{y} rate": rate(idx[x], idx[y]), f"{y}->{x} rate": rate(idx[y], idx[x])} for x, y in NAMED_PAIRS]
    off = [(int(cm[a, b]), a, b) for a in all_ids for b in all_ids if a != b and cm[a, b] > 0]
    off.sort(key=lambda t: (-t[0], t[1], t[2]))
    report["topConfusions"] = [{"true": CLASS_NAMES[a], "pred": CLASS_NAMES[b], "count": c, "rateOfTrue": rate(a, b)} for c, a, b in off[:top_k]]
    ng = NO_GESTURE_ID
    gest = list(GESTURE_IDS)
    ng_support = int(support[ng])
    gesture_support = int(sum(support[i] for i in gest))
    fp_row = {CLASS_NAMES[i]: int(cm[ng, i]) for i in gest}          # no_gesture predicted as gesture i
    fn_col = {CLASS_NAMES[i]: int(cm[i, ng]) for i in gest}          # gesture i predicted as no_gesture
    report["noGesture"] = {
        "support": ng_support,
        "falsePositives": int(sum(fp_row.values())),
        "falsePositiveRate": float(sum(fp_row.values()) / ng_support) if ng_support else None,
        "falseNegatives": int(sum(fn_col.values())),
        "falseNegativeRate": float(sum(fn_col.values()) / gesture_support) if gesture_support else None,
        "absorbedBy": dict(sorted(fp_row.items(), key=lambda kv: -kv[1])),
        "rejectedAsNoGesture": dict(sorted(fn_col.items(), key=lambda kv: -kv[1])),
        "perGestureConfusionWithNoGesture": {CLASS_NAMES[i]: {"->no_gesture": int(cm[i, ng]), "no_gesture->": int(cm[ng, i])} for i in gest},
    }
    return report


def format_summary(rep, title):
    f = lambda v: "n/a" if v is None else f"{v:.4f}"  # noqa: E731
    lines = [f"{title}: n={rep['n']} acc={f(rep['accuracy'])} macroP={f(rep['macroPrecision'])} macroR={f(rep['macroRecall'])} macroF1={f(rep['macroF1'])}"]
    g = rep["groups"]
    lines.append("  groups: " + "  ".join(f"{k}={v['macroF1']:.4f}" for k, v in g.items() if v["macroF1"] is not None))
    lines.append(f"  {'class':14s} {'P':>6s} {'R':>6s} {'F1':>6s} {'n':>7s}")
    for name, v in rep["perClass"].items():
        lines.append(f"  {name:14s} {v['precision']:6.3f} {v['recall']:6.3f} {v['f1']:6.3f} {v['support']:7d}")
    return "\n".join(lines)
