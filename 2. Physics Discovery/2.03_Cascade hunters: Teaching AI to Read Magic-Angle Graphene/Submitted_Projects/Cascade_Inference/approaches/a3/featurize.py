"""Training-side feature extraction (not used by the worker).

Usage:
  .venv/bin/python approaches/a3/featurize.py refs OUT.npz
  .venv/bin/python approaches/a3/featurize.py train START STOP OUT.npz [--baseline]

'refs' stores per-phase and phase-averaged features of the 86 clean references. 'train' generates labeled training
draws training(i) for i in [START, STOP), extracts features with the frozen extractor, stores labels (theta, eps,
w0w1, level, profile), per-side reset coordinates for the mirror diagnostic, extraction seconds, and optionally the
official baseline's prediction on the same draw (comparator for paired training diagnostics). Outputs belong in the
ignored scratch tree; only aggregates are curated.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from extract import ALL_FEATURES, extract  # noqa: E402
from refs import PHASES, reference_table  # noqa: E402


def refs(out):
    t0 = time.perf_counter()
    rows, mu, per = reference_table(PHASES, ALL_FEATURES)
    np.savez(out, features=np.array(ALL_FEATURES), mu=mu, per=per, phases=np.array(PHASES),
             theta=np.array([r["theta"] for r in rows]), eps=np.array([r["eps"] for r in rows]),
             w0w1=np.array([r["w0w1"] for r in rows]), name=np.array([r["name"] for r in rows]))
    print(f"refs: {len(rows)} templates x {len(PHASES)} phases in {time.perf_counter() - t0:.1f} s")
    for j, k in enumerate(ALL_FEATURES):
        print(f"  {k:8s} templates complete {np.isfinite(mu[:, j]).sum():3d}/86  "
              f"range {np.nanmin(mu[:, j]):9.3f} .. {np.nanmax(mu[:, j]):9.3f}")


def train(start, stop, out, with_baseline):
    from src.synthetic import training
    model = None
    if with_baseline:
        from cascade_hunters.baseline import Baseline
        model = Baseline()
    F, lab, sides, secs, base = [], [], [], [], []
    tgen = 0.0
    for i in range(start, stop):
        t0 = time.perf_counter()
        sample, truth = training(i)
        t1 = time.perf_counter()
        f, info = extract(sample["bias"], sample["gate"], sample["didv"], details=True)
        t2 = time.perf_counter()
        tgen += t1 - t0
        secs.append(t2 - t1)
        F.append([f[k] for k in ALL_FEATURES])
        lab.append((i, truth["theta"], truth["eps"], truth["w0w1"], truth["level"], truth["profile"]))
        sd = info.get("sides", {})
        sides.append([sd.get(s, {}).get(k, np.nan) for s in (1, -1) for k in ("R1", "R2")])
        if model is not None:
            p = model.predict(sample["didv"], sample["gate"])
            base.append((p["theta"], p["eps"], p["w0w1"]))
    lab = np.array(lab, dtype=object)
    np.savez(out, features=np.array(ALL_FEATURES), F=np.array(F, dtype=float), index=lab[:, 0].astype(int),
             theta=lab[:, 1].astype(float), eps=lab[:, 2].astype(float), w0w1=lab[:, 3].astype(float),
             level=lab[:, 4].astype(str), profile=lab[:, 5].astype(str), sides=np.array(sides, dtype=float),
             extract_seconds=np.array(secs), baseline=np.array(base, dtype=float).reshape(-1, 3))
    print(f"train [{start},{stop}): n={stop - start} generation {tgen:.1f} s, extraction mean "
          f"{1e3 * np.mean(secs):.1f} ms, max {1e3 * np.max(secs):.1f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["refs", "train"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args()
    if a.mode == "refs":
        refs(a.args[0])
    else:
        train(int(a.args[0]), int(a.args[1]), a.args[2], a.baseline)
