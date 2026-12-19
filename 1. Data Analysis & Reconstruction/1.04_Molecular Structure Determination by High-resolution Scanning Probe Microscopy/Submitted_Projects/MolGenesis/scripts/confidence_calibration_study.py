"""Is the stated confidence in 'candidate A, not B' right as often as it says?

    python scripts/confidence_calibration_study.py out.json [trials]

Toy molecules from tests/ (two rings of blobs, with or without one faint edge feature). Truth is A or B
at random; the image is rotated, shifted, scaled and given noise of one of three kinds, all with the same
per-pixel sigma. Both candidates go through compare(); confidence() gives the correlation-aware
probability and the independent-pixel one. 'mismatch' repeats the white-noise case with the image made
by cubic instead of linear interpolation, so the candidates no longer match the image exactly.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgenesis.validation.compare import compare
from molgenesis.validation.confidence import confidence

N, SIG = 96, 0.05
ANGLES = np.arange(0, 360, 30.0)
CORE = [(r * np.sin(t), r * np.cos(t)) for r in (10, 20) for t in np.linspace(0, 2 * np.pi, 7)[:-1]]

def blobs(points, amp, size=N, width=3.0):
    yy, xx = np.mgrid[:size, :size] - size / 2
    img = np.zeros((size, size))
    for (y, x), a in zip(points, amp):
        img += a * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * width ** 2))
    return img

def noise(kind, rng):
    w = rng.normal(0, 1, (N, N))
    if kind == "smooth": w = ndimage.gaussian_filter(w, 1.5, mode="wrap")              # finite resolution, filtering
    if kind == "lines": w = 0.6 * w + rng.normal(0, 1, (N, 1)) * np.ones((1, N))       # scan-line offsets
    return SIG * w / w.std()

def run(case, kind, side_amp, order, trials, seed=11):
    rng = np.random.default_rng(seed)
    A, B = blobs(CORE + [(0, 31)], [1] * 12 + [side_amp]), blobs(CORE, [1] * 12)
    rows = []
    for _ in range(trials):
        is_a = bool(rng.integers(2)); truth = A if is_a else B
        img = ndimage.shift(ndimage.rotate(truth, 30, reshape=False, order=order, mode="nearest"), rng.uniform(-3, 3, 2), order=order, mode="nearest")
        exp = 3.0 * img + 0.5 + noise(kind, rng)
        c = confidence(compare(A, exp, SIG, angles=ANGLES), compare(B, exp, SIG, angles=ANGLES), SIG)
        rows.append((is_a, c.p_a, c.p_a_white, c.inflation))
    r = np.array(rows, float); y = r[:, 0]
    out = dict(case=case, noise=kind, side_amp=side_amp, trials=trials, median_inflation=float(np.median(r[:, 3])))
    for name, p in (("aware", r[:, 1]), ("independent", r[:, 2])):
        pick = p > 0.5; claimed = np.where(pick, p, 1 - p); right = pick == (y > 0.5); pc = np.clip(p, 1e-12, 1 - 1e-12); hi = claimed > 0.99
        out[name] = dict(accuracy=float(right.mean()), accuracy_se=float(np.sqrt(right.mean() * (1 - right.mean()) / trials)), mean_claimed=float(claimed.mean()),
                         log_loss=float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))), n_over_99=int(hi.sum()), wrong_over_99=int((hi & ~right).sum()))
    return out

if __name__ == "__main__":
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    res = []
    for case, kind, amp, order in (("white", "white", 0.008, 1), ("smooth", "smooth", 0.04, 1), ("lines", "lines", 0.025, 1), ("mismatch", "white", 0.008, 3)):
        res.append(run(case, kind, amp, order, trials)); print(json.dumps(res[-1]), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
