"""Choose the smoothing of the stored A2 model under the official threshold rule.

Run from the repo root: python results/track_a/a2_smooth_choice.py
The official tau is set on about ten clean scans (FAR <= 5 % means: above the highest clean score), so one
clean scan with a spike decides. Here, per smoothing: tau = highest p_deg of 10 clean scans drawn from our
held-back clean scans (7 analytic + 3 sparse, 300 draws), then the share of damaged tune scans missed or
premature, analytic and sparse weighted 0.82 / 0.18 like the official mix. Also the official val split itself.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # first: sets the DLL folder

import numpy as np

from copilot.detect import tip_event as te
from copilot.detect import train
from copilot.features.build import load
from copilot.features.lines import measure_scan

SMOOTH = (1, 2, 4, 8, 16, 32, 64)


def scores(arg: tuple[np.ndarray, float]) -> tuple[np.ndarray, np.ndarray]:
    """Per-line tree score and the informative flag of one scan from its measurements."""
    F, px = arg
    X = te.temporal_scan(F, px)
    return te.predict(X, te.load_model()["det"])[:, 0], X[:, 3] > 0


def official(entry: dict) -> tuple[np.ndarray, np.ndarray]:
    t, r, info = scoring.load_scan(entry)
    px = float(info["pixel_size_nm"])
    return scores((measure_scan(t, r, px).astype(np.float32), px))


def crossing(p: np.ndarray, tau: float) -> np.ndarray:
    """First line with p >= tau per scan, -1 if none."""
    return np.where(p[:, -1] >= tau, np.argmax(p >= tau, axis=1), -1)


if __name__ == "__main__":
    _, _, _, Fc, labc = train._data()
    sets = {"clean": (Fc, labc), "tune": load("tune")[::2], "tune_sparse": load("tune_sparse")[::2]}
    val = scoring.load_entries("val")
    with ProcessPoolExecutor(10) as pool:
        S = {k: list(pool.map(scores, [(f, float(lab["pixel_size_nm"])) for f, lab in zip(F, labs)], chunksize=8))
             for k, (F, labs) in sets.items()}
        S["val"] = list(pool.map(official, val))
    labs = {k: v[1] for k, v in sets.items()} | {"val": [e["labels"] for e in val]}
    rng = np.random.default_rng(0)
    src = np.array([lab["sample_source"] == "analytic" for lab in labs["clean"]])
    draws = [np.r_[rng.choice(np.flatnonzero(src), 7, replace=False), rng.choice(np.flatnonzero(~src), 3, replace=False)]
             for _ in range(300)]
    print("smooth | ours: median tau, lost share (analytic / sparse / mix) | official val: tau, missed, premature")
    for smooth in SMOOTH:
        P = {k: np.stack([te.accumulate(s, info, smooth) for s, info in v]) for k, v in S.items()}
        top = P["clean"][:, -1]
        taus = np.array([np.nextafter(top[d].max(), 2) for d in draws])
        lost = {}
        for k in ("tune", "tune_sparse"):
            dmg = np.array([lab["degradation_class"] > 0 for lab in labs[k]])
            onset = np.array([lab["onset_line"] for lab in labs[k]])[dmg]
            lost[k] = np.mean([((c := crossing(P[k][dmg], t)) < onset).mean() for t in taus[:100]])
        cls = np.array([lab["degradation_class"] for lab in labs["val"]])
        onset = np.array([lab["onset_line"] for lab in labs["val"]])
        tau_v = np.nextafter(P["val"][cls == 0, -1].max(), 2)
        c = crossing(P["val"][cls > 0], tau_v)
        print(f"{smooth:6d} | {np.median(taus):.3f}, {lost['tune']:.3f} / {lost['tune_sparse']:.3f} / "
              f"{0.82 * lost['tune'] + 0.18 * lost['tune_sparse']:.3f} | {tau_v:.4f}, {(c < 0).sum()}, "
              f"{((c >= 0) & (c < onset[cls > 0])).sum()}", flush=True)
