import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import label as cc_label

from src.synthetic import benchmark as B


def test_reproducible_and_seed_sensitive():
    a, b, c = B.generate(3), B.generate(3), B.generate(4)
    assert B.array_digest(a) == B.array_digest(b)
    assert B.array_digest(a) != B.array_digest(c)


def test_shapes_labels_alignment():
    d = B.generate(5, 32, "mid")
    assert d["forward"].shape == d["labels"].shape == (256, 256) == d["boundary"].shape
    # every label is one 8-connected region (convex cells; rasterisation can break 4-connectivity at diagonal slivers)
    for k in range(1, d["labels"].max() + 1):
        assert cc_label(d["labels"] == k, connectivity=2).max() == 1
    # region count near the design count 65536/(pi*(d_px/2)^2)
    n_exp = 65536 / (np.pi * (32 / 1.953125 / 2) ** 2)
    assert 0.7 * n_exp < d["labels"].max() < 1.3 * n_exp
    # image-mask alignment: the reference gradient is larger on ground-truth boundaries than in cell interiors
    g = np.hypot(*np.gradient(d["reference"]))
    assert g[d["boundary"]].mean() > 1.5 * g[~d["boundary"]].mean()


def test_scale_blocks_change_region_count():
    n20, n32, n48 = (B.generate(7, dn)["labels"].max() for dn in (20, 32, 48))
    assert n20 > n32 > n48


def test_lag_noise_and_correlation_match_config():
    cfg = B.load_config()
    d = B.generate(11, 32, "mid", cfg=cfg)
    c = d["params"]["lag_c_px"]
    assert -1.6 <= c <= -0.1
    gx = np.gradient(gaussian_filter(d["reference"], 1.0), axis=1)
    diff = d["forward"] - d["backward"]
    est = np.sum(diff * gx) / np.sum(gx * gx)
    assert abs(est - c) < 0.25 * abs(c) + 0.15            # lag recovered with the sign convention used in the real-scan measurement
    resid = diff - c * gx
    assert abs(resid.std() / np.sqrt(2) - 0.135) < 0.03   # noise sigma at the mid level
    n = d["forward"] - gaussian_filter(d["reference"], 0) * 0 - d["reference"]
    nx = np.corrcoef(n[:, :-1].ravel(), n[:, 1:].ravel())[0, 1]
    ny = np.corrcoef(n[:-1].ravel(), n[1:].ravel())[0, 1]
    assert nx > 0.6 and ny < 0.4                           # fast axis (x) correlated, slow axis not


def test_shared_noise_and_streak_options():
    a = B.generate(2, shared_noise=0.0)
    s = B.generate(2, shared_noise=0.3)
    na, ns = [(x["forward"] - x["backward"]).std() for x in (a, s)]
    assert ns < na                                          # shared noise cancels in the difference
    st = B.generate(2, stress_streak=True)
    assert st["params"]["streak_sigma_nm"] == 0.02


def test_blocks_disjoint_and_heldout_guard(tmp_path):
    seeds = {k: set(B.block_seeds(k)) for k in ("development", "held_out", "robustness", "scale")}
    keys = list(seeds)
    for i in range(4):
        for j in range(i + 1, 4):
            assert not seeds[keys[i]] & seeds[keys[j]]
    assert (min(seeds["development"]), max(seeds["development"])) == (0, 19)
    assert (min(seeds["held_out"]), max(seeds["held_out"])) == (1000, 1039)
    assert (min(seeds["robustness"]), max(seeds["robustness"])) == (2000, 2019)
    ent = B.write_block(tmp_path / "blk", "development", [dict(seed=0), dict(seed=1)])
    assert all(e["seed"] in seeds["development"] for e in ent)
    try:
        B.write_block(tmp_path / "blk", "development", [dict(seed=0)])
        raise AssertionError("overwrite allowed")
    except FileExistsError:
        pass
