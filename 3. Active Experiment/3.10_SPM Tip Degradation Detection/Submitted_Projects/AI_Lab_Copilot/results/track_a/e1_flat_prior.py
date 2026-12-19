"""Is the tree score partly "late in the scan, so probably damaged"? Refits without that prior.

Run from the repo root: F:/Anaconda/envs/microhack/python.exe results/track_a/e1_flat_prior.py
The label of a row is "damaged so far"; its base rate rises with the line number y, so the trees learn y as a prior.
Variants of the detection trees (class trees as stored), each on row phases 0 and 3 (see n1_refit_ci.py):
  base     as train.fit
  flat     row weights: both labels weigh the same within every 64-line bin of y (weight at most CLIP)
  noy      y and n_info hidden from the trees, no weights
  flat_noy both
Level per model: at most 5 % of the 2250 held-back clean scans alarm (1500 analytic + 750 sparse, pooled). Numbers on tune
and tune_sparse; official val is not looked at. Models: ../HackathonNSF_ext/copilot_data/e1/<variant>_<phase>.npz.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import numpy as np

import n1_refit_ci as n1
from copilot.detect import tip_event as te
from copilot.detect import train
from copilot.features.build import DATA, load

OUT = DATA / "e1"
BIN, CLIP = 64, 20.0
VARIANTS = ("base", "flat", "noy", "flat_noy")
PARAMS = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0)
HIDE = [te.NAMES.index("y"), te.NAMES.index("n_info")]


def flat_weights(y_line: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Weight per row so that both labels have the same total within each bin of lines; the bin total stays."""
    b = y_line.astype(int) // BIN
    n = np.zeros((b.max() + 1, 2))
    np.add.at(n, (b, label.astype(int)), 1)
    return np.minimum(n.sum(1)[b] / (2 * n[b, label.astype(int)]), CLIP)


def fit(phase: int) -> None:
    todo = [v for v in VARIANTS if not (OUT / f"{v}_{phase}.npz").exists()]
    if not todo:
        return
    F, vis, labels, _, _ = train._data()
    X, y, _, _ = train._rows(F, vis, labels, phase)
    del F, vis
    stored, line = te.load_model(), X[:, 1].copy()
    for v in sorted(todo, key=lambda v: "noy" in v):  # the hidden columns are overwritten last
        t0 = time.time()
        if "noy" in v:
            X[:, HIDE] = 0.0
        det = train.fit_trees(X, y, flat_weights(line, y) if "flat" in v else None, **PARAMS)
        n1.save(OUT / f"{v}_{phase}.npz", names="|".join(te.NAMES), smooth=stored["smooth"],
                **{f"{part}_{k}": a for part, t in (("det", det), ("cls", stored["cls"])) for k, a in zip(n1.KEYS, t)})
        print(f"{v} phase {phase}: fitted in {time.time() - t0:.0f} s", flush=True)


def read(path: Path) -> dict:
    with np.load(path) as a:
        return {"smooth": int(a["smooth"]), **{part: tuple(np.ascontiguousarray(a[f"{part}_{k}"]) for k in n1.KEYS)
                                               for part in ("det", "cls")}}


def curves(model: dict, F: np.ndarray, labels: list[dict]) -> np.ndarray:
    with ProcessPoolExecutor(4, initializer=n1._init, initargs=(model,)) as pool:
        return np.stack([r[0] for r in pool.map(n1._score, [(f, float(lab["pixel_size_nm"])) for f, lab in zip(F, labels)],
                                                chunksize=8)])


def outcome(P: np.ndarray, labels: list[dict], tau: float) -> tuple[str, np.ndarray]:
    """Text and cost per damaged scan (delay; all remaining lines when missed or premature, as the organisers count)."""
    cls = np.array([lab["degradation_class"] for lab in labels])
    on = np.array([lab["onset_line"] for lab in labels])
    hit = np.where(P[:, -1] >= tau, np.argmax(P >= tau, axis=1), -1)
    d = cls > 0
    cost = np.where(hit >= on, hit - on, P.shape[1] - on)
    miss = [int((hit[cls == c] < 0).sum()) for c in (1, 2, 3, 4)]
    return (f"FAR {(hit[~d] >= 0).mean():.3f} missed {sum(miss):3d} {miss} premature {int((d & (hit >= 0) & (hit < on)).sum()):2d} "
            f"cost median {np.median(cost[d]):5.1f} mean {cost[d].mean():5.1f}"), cost[d]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for phase in (0, 3):
        fit(phase)
    sets = {}
    for name in ("clean_calib", "clean_sparse"):
        F, _, lab = load(name)
        sets[name] = (F[len(lab) // 2:].copy(), lab[len(lab) // 2:])
    for name in ("tune", "tune_sparse"):
        F, _, lab = load(name)
        sets[name] = (F, lab)
    for phase in (0, 3):
        for v in VARIANTS:
            model = read(OUT / f"{v}_{phase}.npz")
            P = {k: curves(model, *s) for k, s in sets.items()}
            clean = np.r_[P["clean_calib"][:, -1], P["clean_sparse"][:, -1]]
            tau = float(np.nextafter(np.sort(clean)[::-1][int(0.05 * clean.size)], 2))
            print(f"\n{v} phase {phase}: level {tau:.4f}; clean final p median {np.median(clean):.3f}, 95 % {np.quantile(clean, .95):.3f}")
            for k in ("tune", "tune_sparse"):
                print(f"   {k:11} {outcome(P[k], sets[k][1], tau)[0]}", flush=True)
