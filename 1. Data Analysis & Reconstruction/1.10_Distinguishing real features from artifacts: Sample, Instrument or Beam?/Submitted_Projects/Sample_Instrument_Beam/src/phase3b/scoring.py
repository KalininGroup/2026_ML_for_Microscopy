"""Evaluation metrics, using the unmodified official scorer for the challenge score."""

from __future__ import annotations

import importlib.util
from functools import lru_cache

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.phase3b.config import CONTESTED_SPECIMENS, OFFICIAL_CHALLENGE, ORIGINS


@lru_cache(maxsize=1)
def official_scorer():
    """Import `score_origin.py` from the pinned official submodule without modification."""
    spec = importlib.util.spec_from_file_location("score_origin", OFFICIAL_CHALLENGE / "score_origin.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if tuple(module.ORIGINS) != ORIGINS or tuple(module.CONTESTED) != CONTESTED_SPECIMENS:
        raise RuntimeError("Official scorer constants differ from Phase 3B constants")
    return module


def official_score(y_true, y_pred, specimen) -> dict:
    """Challenge score exactly as `score_origin.score` computes it (unrounded and rounded)."""
    scorer = official_scorer()
    y_true, y_pred, specimen = map(np.asarray, (y_true, y_pred, specimen))
    pairs = list(zip(y_true, y_pred))
    contested = np.isin(specimen, CONTESTED_SPECIMENS)
    hard = [pair for pair, keep in zip(pairs, contested) if keep]
    all_f1 = scorer.macro_f1(pairs)
    contested_f1 = scorer.macro_f1(hard) if hard else float("nan")
    truth_rows = [
        {"case": f"c{i}", "split": "test", "origin": t, "specimen": s}
        for i, (t, s) in enumerate(zip(y_true, specimen))
    ]
    rounded = scorer.score({f"c{i}": p for i, p in enumerate(y_pred)}, truth_rows)
    return {
        "macro_f1": all_f1,
        "contested_macro_f1": contested_f1,
        "challenge_score": (all_f1 + contested_f1) / 2,
        "official_rounded": rounded,
    }


def full_metrics(y_true, y_pred, specimen) -> dict:
    """Accuracy, official score components, per-class P/R/F1 and confusion matrix."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(ORIGINS), zero_division=0
    )
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        **{k: v for k, v in official_score(y_true, y_pred, specimen).items() if k != "official_rounded"},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(ORIGINS)).tolist(),
    }
    for i, origin in enumerate(ORIGINS):
        out[f"precision_{origin}"] = float(precision[i])
        out[f"recall_{origin}"] = float(recall[i])
        out[f"f1_{origin}"] = float(f1[i])
        out[f"support_{origin}"] = int(support[i])
    return out


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (accuracy or recall)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def bootstrap_metrics(y_true, y_pred, specimen, n_boot: int = 2000, seed: int = 20261218) -> dict:
    """Case-resampling percentile bootstrap (95%) for accuracy, macro-F1 and challenge score."""
    rng = np.random.default_rng(seed)
    y_true, y_pred, specimen = map(np.asarray, (y_true, y_pred, specimen))
    n = len(y_true)
    acc, mf1, chal = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        s = official_score(y_true[idx], y_pred[idx], specimen[idx])
        acc.append(np.mean(y_true[idx] == y_pred[idx]))
        mf1.append(s["macro_f1"])
        if not np.isnan(s["contested_macro_f1"]):
            chal.append(s["challenge_score"])
    q = lambda values: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
    return {"accuracy_ci95": q(acc), "macro_f1_ci95": q(mf1), "challenge_score_ci95": q(chal)}
