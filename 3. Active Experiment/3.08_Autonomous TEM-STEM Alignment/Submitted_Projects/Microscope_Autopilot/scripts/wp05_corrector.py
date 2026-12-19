"""WP05 corrector-ronch: training data, calibration fit, bias check and held-out validation.

Uses tem.challenge + tem.reveal on LOCAL training seeds only (never 1-20), as the challenge README allows.
The submission (submissions/tem_align.py) never calls them.

  python scripts/wp05_corrector.py collect 1001 1301   # 2 known small-residual states per seed -> runs/wp05/train_*.npz
  python scripts/wp05_corrector.py fit                 # affine map raw -> residual, prints _CAL_A / _CAL_B literals
  python scripts/wp05_corrector.py bias 1351 1367      # loop fixed point on training seeds (add mean to _CAL_B)
  python scripts/wp05_corrector.py validate 1301 1351  # held-out seeds: align() then the true score
"""
import glob
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "TEM-view-hackathon-2026" / "kit"))
OUT = ROOT / "runs" / "wp05"

spec = importlib.util.spec_from_file_location("sub", ROOT / "submissions" / "tem_align.py")
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

SCALE = np.array([2, 2, 2, 35, 35, 100, 100, 4.6, 4.6, 4.6])   # "near" residual draw, knob units


def residual(k, mis):
    """True residual = knob + hidden, as 10-vector in knob units (verified: full cancel scores 100)."""
    return np.array([k[0] + mis["df"], k[1] + mis["A1"][0], k[2] + mis["A1"][1], k[3] + mis["B2"][0],
                     k[4] + mis["B2"][1], k[5] + mis["A2"][0], k[6] + mis["A2"][1], k[7] + mis["C3"],
                     k[8] + mis["A3"][0], k[9] + mis["A3"][1]])


def raw_measure(tem):
    """Raw (uncalibrated) Hessian fit at the current knobs, same pipeline as the submission."""
    k = sub._knobs_now(tem)
    gs = []
    for d in (sub._PROBE_NM, -sub._PROBE_NM):
        kk = k.copy(); kk[0] += d; sub._apply(tem, kk)
        gs.append(np.asarray(tem.acquire().image, float))
    sub._apply(tem, k)
    ys, xs = np.nonzero(gs[0] > 0)
    cy, cx = ys.mean(), xs.mean()
    rad_px = 45e-3 / math.sqrt(len(ys) / math.pi)
    gy, gx = np.mgrid[0:256:sub._STEP, 0:256:sub._STEP]
    dx, dy = gx - cx, gy - cy
    r = np.hypot(dx, dy); m = (r >= sub._RMIN) & (r <= sub._RMAX)
    B = sub._hess_basis(dx[m] * rad_px, dy[m] * rad_px)
    g = [sub._tensor(p).reshape(3, 256, 256)[:, gy[m], gx[m]].ravel() for p in gs]
    return np.linalg.lstsq(B, (g[0] - g[1]) / (4 * sub._S * sub._PROBE_NM * 10), rcond=None)[0]


def main():
    import temview_kit as tk
    mode = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "fit":
        d = [np.load(f) for f in sorted(glob.glob(str(OUT / "train_*.npz")))]
        R = np.concatenate([x["R"] for x in d]); E = np.concatenate([x["E"] for x in d])
        X = np.hstack([E, np.ones((len(R), 1))])
        W = np.linalg.solve(X.T @ X + 1e-3 * np.eye(11), X.T @ R)
        print(f"{len(R)} states")
        print("_CAL_A = np.array([\n" + "".join("    [" + ", ".join("%.5g" % v for v in row) + "],\n" for row in W[:10]) + "])")
        print("_CAL_B = np.array([" + ", ".join("%.5g" % v for v in W[10]) + "])")
        return
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    assert lo > 20, "never use the development seeds 1-20 for training or tuning"
    tem = tk.connect(); tem.set(kV=200)
    R, E, rows = [], [], []
    for seed in range(lo, hi):
        info = tem.challenge("corrector-ronch", seed=seed)
        task = {"id": "corrector-ronch", "target": (info or {}).get("target", {}), "task": "", "budget": 150}
        if mode == "collect":
            mis = tem.reveal()["hidden"]["mis"]
            rng = np.random.default_rng(seed)
            for mult in (1.0, 3.0):
                r = rng.uniform(-1, 1, 10) * SCALE * mult
                k = r - residual(np.zeros(10), mis)
                sub._apply(tem, k)
                R.append(r); E.append(raw_measure(tem))
        elif mode == "bias":
            mis = tem.reveal()["hidden"]["mis"]
            sub._QUIET = -1.0
            task["budget"] = 70
            r = residual(sub._correct_ronch(tem, task), mis)
            rows.append(r)
            print(seed, tem.score()["score"], np.round(r, 2), flush=True)
        elif mode == "validate":
            n = [0]; orig = tem.acquire
            def counting(*a, **kw):
                n[0] += 1; return orig(*a, **kw)
            tem.acquire = counting
            t = time.time()
            sub.align(tem, task)
            tem.acquire = orig
            sc = tem.score()
            rows.append((seed, sc["score"], n[0]))
            print(seed, sc["score"], sc["phase_error"], n[0], round(time.time() - t, 1), flush=True)
        tem.end_challenge()
    tem.close()
    if mode == "collect":
        np.savez(OUT / f"train_{lo}_{hi}.npz", R=np.array(R), E=np.array(E))
        print("saved", len(R), "states")
    elif mode == "bias":
        print("mean fixed point (add to _CAL_B):", np.round(np.mean(rows, 0), 3).tolist())
    else:
        s = np.array([r[1] for r in rows])
        print(f"MEAN {s.mean():.2f} min {s.min()} n {len(s)} mean_acq {np.mean([r[2] for r in rows]):.1f}")


if __name__ == "__main__":
    main()
