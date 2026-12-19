# DEV ONLY: uses ground truth for development, never used by the agent
# Development script; excluded from the agent execution path.
"""DEV ONLY: split agent error into measurement error (measured vs true of the SAME strand) and selection bias
(true diameters of measured strands vs the sample's truth distribution)."""
import pathlib, sys, tomllib, numpy as np, temtwin
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import agent as A
from oracle import truth_q, w1, Q
ROOT = pathlib.Path(__file__).resolve().parents[2]
budget = float(sys.argv[1])
for s in sys.argv[2:]:
    text = (ROOT / f"tem_cnt_data/train/{s}.toml").read_text(); tq = truth_q(text)
    scope, truth = temtwin.open(tomllib.loads(text)["name"], samples=[text], n=512)
    ag = A.Agent(scope, text.splitlines()[0], budget)
    for _, q in ag.run(): pass
    meas, true = [], []
    for d, p in zip(ag.diams, ag.meas_pos):
        best = None
        for t in truth.tubes(p[0]-60e-9, p[1]-60e-9, p[0]+60e-9, p[1]+60e-9):
            a, b = np.array(t["a"][:2]), np.array(t["b"][:2]); u = b-a; L = np.linalg.norm(u)+1e-30; u /= L
            dist = np.linalg.norm(a + np.clip((p-a)@u, 0, L)*u - p)
            if best is None or dist < best[0]: best = (dist, t["outer"]*1e9)
        meas.append(d); true.append(best[1] if best and best[0] < 20e-9 else np.nan)
    meas, true = np.array(meas), np.array(true); ok = np.isfinite(true)
    rel = (meas[ok] - true[ok]) / true[ok]
    print(f"{s}: n={len(meas)} matched={ok.sum()}  truth median {np.quantile(tq,.5):.2f}  "
          f"measured median {np.median(meas) if len(meas) else np.nan:.2f}  true-of-measured median {np.nanmedian(true) if ok.any() else np.nan:.2f}  "
          f"meas err median {np.median(rel)*100 if ok.any() else np.nan:+.1f}% MAE {np.mean(abs(rel))*100 if ok.any() else np.nan:.1f}%  "
          f"W1: raw-meas {w1(meas, tq):.3f} true-of-measured {w1(true[ok], tq) if ok.any() else np.nan:.3f} final {w1(q, tq):.3f}")
