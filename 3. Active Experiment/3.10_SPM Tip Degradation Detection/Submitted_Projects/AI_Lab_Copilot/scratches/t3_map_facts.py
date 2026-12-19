"""Track T: facts for the tip_map record: orientation, error estimate, and a depth limit that needs no truth."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.contracts import Lobe, TipParams, render_tip
for px in (1., 5.):
    k = render_tip(TipParams(2., 15., 0., "cone", (Lobe(20., 10., 0., 2., kind="apex"),)), px, (40, 72))
    assert abs(k[40 + int(10/px), 72 + int(20/px)]) < 1e-9 and k[40 - int(10/px), 72 - int(20/px)] < -5
print("orientation ok")
for n in ("tune", "tune_sparse"):
    z = np.load(Path(sys.argv[1]) / f"{n}.npz")
    rel, K, T = z["relief"], z["kernel"], z["true_kernel"]
    f = -rel[:, None, None]
    a, b = np.maximum(K, f), np.maximum(T, f)
    e = np.abs(a-b).sum((1, 2)) / np.maximum(((a > f) | (b > f)).sum((1, 2)), 1)
    own = np.exp(z["log_err"]) - .05
    q = z["ptp"] / np.maximum(rel, .01)
    print(n, f"mean own estimate {own.mean():.2f}, real error {e.mean():.2f}, rank corr {np.corrcoef(own.argsort().argsort(), e.argsort().argsort())[0,1]:.2f}, own<0 share {np.mean(own<0):.2f}")
    for lo, hi in ((0, 1), (1, 3), (3, 10), (10, 99)):
        m = (rel >= lo) & (rel < hi); print(f"   relief {lo}-{hi}: window p-p / relief, 10/50/90 %: {np.percentile(q[m], [10,50,90]).round(2)}; p-p {np.percentile(z['ptp'][m],[10,50,90]).round(1)}")
