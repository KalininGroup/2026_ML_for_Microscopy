"""Fit the trees of `copilot.detect.tip_event` on our own scan lists and write `model_v1.npz` (A2).

    conda run -n microhack --no-capture-output python -m copilot.detect.train          # fit, write, evaluate
    conda run -n microhack --no-capture-output python -m copilot.detect.train eval     # evaluate the stored model

Data: `copilot.features.build.load` of FIT_LISTS (all classes; analytic and sparse scenes) and the first half
of each of CLEAN_LISTS (clean only).
Detection target per line: 1 if the tip has changed and the change has been visible (vis > 0.3 nm) on some
line so far; lines between an onset and its first visible line are left out. Class target: the damage class,
on the last lines of the damaged scans. Scikit-learn's HistGradientBoosting does the fitting; its trees are
exported as node arrays, so inference needs no scikit-learn.

Evaluation (`evaluate`, organisers' `metrics.score_scans`): TUNE_LISTS, tau from the second halves of
CLEAN_LISTS at a false-alarm rate <= 5 %. None of them is used for fitting.
"""
from __future__ import annotations

import sys

import numpy as np

from copilot.detect import tip_event as te
from copilot.features.build import load
from copilot.official.scoring import _setup_path

VISIBLE_NM = 0.3
SMOOTH_CHOICES = (1, 2, 4, 8, 16, 32)
DET_PARAMS = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0)
CLS_PARAMS = dict(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0)


def fit_trees(X: np.ndarray, y: np.ndarray, weight: np.ndarray | None = None, **params) -> tuple:
    """Fit boosted trees (optional weight per row); node arrays (feat, thr, left, right, value, roots, base)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(early_stopping=False, random_state=0, **params).fit(X, y, sample_weight=weight)
    feat, thr, left, right, value, roots = [], [], [], [], [], []
    offset = 0
    for iteration in model._predictors:
        roots.append([])
        for tree in iteration:
            nodes = tree.nodes
            leaf = nodes["is_leaf"].astype(bool)
            feat.append(np.where(leaf, -1, nodes["feature_idx"]).astype(np.int64))
            thr.append(nodes["num_threshold"].astype(np.float64))
            left.append(nodes["left"].astype(np.int64) + offset)
            right.append(nodes["right"].astype(np.int64) + offset)
            value.append(nodes["value"].astype(np.float64))
            roots[-1].append(offset)
            offset += nodes.size
    trees = (*(np.concatenate(a) for a in (feat, thr, left, right, value)), np.array(roots, np.int64),
             np.ravel(model._baseline_prediction).astype(np.float64))
    check = X[:: max(1, X.shape[0] // 2000)]
    want = model.decision_function(check).reshape(check.shape[0], -1)
    assert np.allclose(te.predict(check, trees), want, atol=1e-8), "exported trees differ from scikit-learn"
    return trees


def run(F: np.ndarray, labels: list[dict], model: dict) -> tuple[np.ndarray, np.ndarray]:
    """p_deg (n, n_lines) and final class probabilities (n, 5) of scans given by their measurements."""
    p = np.empty(F.shape[:2])
    final = np.empty((F.shape[0], 5))
    for i, lab in enumerate(labels):
        X = te.temporal_scan(F[i], float(lab["pixel_size_nm"]))
        p[i] = te.accumulate(te.predict(X, model["det"])[:, 0], model["smooth"])
        final[i] = te.class_probs(p[i, -1], te.predict(X[-1:], model["cls"])[0])
    return p, final


def evaluate(p: np.ndarray, final: np.ndarray, labels: list[dict], tau: float) -> dict:
    """The organisers' report (`metrics.score_scans`) for per-line p_deg, final class probabilities, labels."""
    _setup_path()
    from evaluation import metrics
    return metrics.score_scans([{"scan_id": lab["scan_id"], "degradation_class": lab["degradation_class"],
                                 "onset_line": lab["onset_line"], "n_lines": p.shape[1], "p_deg": p[i],
                                 "final_class_probs": final[i]} for i, lab in enumerate(labels)], tau)


def calibrate(p_clean: np.ndarray) -> float:
    """tau: smallest threshold that at most 5 % of the given clean scans reach (organisers' rule)."""
    _setup_path()
    from evaluation import metrics
    return metrics.calibrate_threshold(p_clean.max(axis=1))


def describe(report: dict, title: str) -> str:
    """Outcomes, latency (median / mean, all and per class), macro-F1 and confusion matrix as text."""
    o, lat = report["trigger_outcomes_degraded"], report["latency_lines"]
    by = "  ".join(f"c{c}: {v['median']:.0f}/{v['mean']:.0f} (n {v['n']})"
                   for c, v in report["latency_lines_by_class"].items() if v["n"])
    return (f"{title}: tau {report['tau']:.4f}, FAR {report['false_alarm_rate_clean']:.3f}, "
            f"missed {o['missed']}, premature {o['premature']}, valid {o['valid']} of {lat['n']}, "
            f"latency median {lat['median']:.1f} / mean {lat['mean']:.1f}, macro-F1 {report['macro_f1']:.3f}\n"
            f"  latency median/mean by class: {by}\n"
            f"  confusion (true rows, predicted columns): {report['confusion_true_by_predicted']}")


def _rows(F: np.ndarray, vis: np.ndarray, labels: list[dict], phase: int = 0, step: int = 6,
          temporal=te.temporal_scan) -> tuple[np.ndarray, ...]:
    """Training rows: every `step`-th line from FIRST_LINE on for detection, the last lines for the class.

    `phase` shifts the row phase of scan i to (i + phase) % step (detection) and (i + phase) % 16 (class); phases
    0..5 give disjoint detection rows (refit noise, `results/track_a/n1_refit_ci.py`). 0 = the stored model.
    `temporal(F_scan, px)` makes the feature rows (`results/track_a/d2_mixed.py`); the defaults are the stored model's.
    """
    Xd, yd, Xc, yc = [], [], [], []
    for i, lab in enumerate(labels):
        X = temporal(F[i], float(lab["pixel_size_nm"]))
        lines = np.arange(te.FIRST_LINE + (i + phase) % step, X.shape[0], step)  # 6: memory, with 12750 fitting scans
        seen = np.maximum.accumulate(vis[i]) > VISIBLE_NM
        cls, onset = lab["degradation_class"], lab["onset_line"]
        keep = lines[(lines < onset) | seen[lines]] if cls else lines
        Xd.append(X[keep])
        yd.append(seen[keep])
        if cls:
            last = np.arange(X.shape[0] - 128 + (i + phase) % 16, X.shape[0], 16)
            last = np.append(last[seen[last]], X.shape[0] - 1)
            Xc.append(X[last])
            yc.append(np.full(last.size, cls))
        else:  # no class rows, but a clean-only batch must concatenate too
            Xc.append(X[:0])
            yc.append(np.full(0, cls))
    return np.concatenate(Xd), np.concatenate(yd), np.concatenate(Xc), np.concatenate(yc)


def fit(F: np.ndarray, vis: np.ndarray, labels: list[dict], phase: int = 0) -> dict:
    """Detection and class trees from measurement sets (`phase`: row phase, see `_rows`)."""
    Xd, yd, Xc, yc = _rows(F, vis, labels, phase)
    print(f"fit: {Xd.shape[0]} detection rows ({yd.mean():.2f} positive), {Xc.shape[0]} class rows", flush=True)
    det = fit_trees(Xd, yd, **DET_PARAMS)
    cls = fit_trees(Xc, yc, **CLS_PARAMS)
    return {"det": det, "cls": cls, "smooth": 4}


FIT_LISTS = ("train", "train_sparse")
CLEAN_LISTS = ("clean_calib", "clean_sparse")  # first half of what is built: fitting, second half: tau
TUNE_LISTS = ("tune", "tune_sparse")


def _data() -> tuple[np.ndarray, np.ndarray, list[dict], np.ndarray, list[dict]]:
    """Fitting set (FIT_LISTS + first halves of CLEAN_LISTS) and the clean measurements kept for tau.

    The halves follow the number of finished chunks, so build a clean list completely before fitting.
    """
    F, vis, labels, Fc, labc = [], [], [], [], []
    for name in FIT_LISTS:
        f, v, lab = load(name)
        F.append(f), vis.append(v), labels.extend(lab)
    for name in CLEAN_LISTS:
        f, v, lab = load(name)
        half = len(lab) // 2
        F.append(f[:half]), vis.append(v[:half]), labels.extend(lab[:half])
        Fc.append(f[half:]), labc.extend(lab[half:])
    return np.concatenate(F), np.concatenate(vis), labels, np.concatenate(Fc), labc


def train() -> None:
    """Choose the smoothing on held-out fitting scans, refit on all, write the model file."""
    F, vis, labels, _, _ = _data()
    n = len(labels)
    # 7, not 5: the lists cycle through the five classes, so every fifth scan is one single class
    held = np.arange(n) % 7 == 6
    assert {lab["degradation_class"] for lab, h in zip(labels, held) if not h} >= {0, 1, 2, 3, 4}
    print(f"{n} scans; smoothing chosen on {held.sum()} held-out ones", flush=True)
    part = fit(F[~held], vis[~held], [lab for lab, h in zip(labels, held) if not h])
    lab_h = [lab for lab, h in zip(labels, held) if h]
    clean = np.array([lab["degradation_class"] == 0 for lab in lab_h])
    best = None
    for smooth in SMOOTH_CHOICES:
        part["smooth"] = smooth
        p, final = run(F[held], lab_h, part)
        report = evaluate(p, final, lab_h, calibrate(p[clean]))
        print(describe(report, f"held-out, smooth {smooth}"), flush=True)
        if best is None or report["latency_lines"]["mean"] < best[0]:
            best = (report["latency_lines"]["mean"], smooth)
    model = fit(F, vis, labels)
    model["smooth"] = best[1]
    arrays = {f"{part}_{key}": a for part in ("det", "cls") for key, a in
              zip(("feat", "thr", "left", "right", "value", "roots", "base"), model[part])}
    if te.MODEL.exists():
        raise FileExistsError(f"{te.MODEL} is in use and is never overwritten; set te.MODEL to a new file")
    np.savez_compressed(te.MODEL, names="|".join(te.NAMES), smooth=best[1], **arrays)
    print(f"smooth {best[1]}; wrote {te.MODEL}", flush=True)


def evaluate_tune() -> None:
    """Offline numbers of the stored model on TUNE_LISTS, one tau from the held-back clean scans of all lists."""
    model = te.load_model()
    _, _, _, Fc, labc = _data()
    p_clean, _ = run(Fc, labc, model)
    tau = calibrate(p_clean)
    print(f"tau {tau:.5f} from {len(labc)} held-back clean scans")
    for src in sorted({lab["sample_source"] for lab in labc}):
        sel = [i for i, lab in enumerate(labc) if lab["sample_source"] == src]
        print(f"  clean {src}: {(p_clean[sel].max(axis=1) >= tau).mean():.3f} reach tau (n {len(sel)})")
    for name in TUNE_LISTS:
        F, vis, labels = load(name)
        p, final = run(F, labels, model)
        print(describe(evaluate(p, final, labels, tau), name))
        for px in (1.0, 5.0):
            sel = [i for i, lab in enumerate(labels) if lab["pixel_size_nm"] == px]
            print(describe(evaluate(p[sel], final[sel], [labels[i] for i in sel], tau), f"{name} {px:g} nm/px"))
        hidden = [i for i, lab in enumerate(labels) if lab["degradation_class"] and vis[i].max() <= VISIBLE_NM]
        missed = [i for i, lab in enumerate(labels) if lab["degradation_class"] and p[i].max() < tau]
        print(f"{name}: {len(hidden)} damaged scans never visible, {len(set(missed) - set(hidden))} visible "
              f"but missed")


if __name__ == "__main__":
    if sys.argv[1:] != ["eval"]:
        train()
    evaluate_tune()
