"""Equal-weight average of every neural model's held-out probabilities, same folds and scorer as everything else.
The member list is fixed in advance (all k_* finals, plus the laptop U-Net if present), so nothing is picked by its score on the 9 images.
Usage: .venv/bin/python bm111/ensemble.py"""
from common import *
N = sorted(p.stem[5:] for p in (B / "cache").glob("prob_k_*.npz") if not p.stem.endswith("_teacher") and "ens" not in p.stem)
if (B / "cache/prob_unet34_s0.npz").exists(): N.append("unet34_s0")
assert len(N) > 1, f"need at least two models, found {N}"; print("members", N)
Z = [np.load(B / f"cache/prob_{n}.npz") for n in N]
evaluate("ens_all", {i: np.mean([z[i].astype(np.float32) for z in Z], 0) for i in IDS})
