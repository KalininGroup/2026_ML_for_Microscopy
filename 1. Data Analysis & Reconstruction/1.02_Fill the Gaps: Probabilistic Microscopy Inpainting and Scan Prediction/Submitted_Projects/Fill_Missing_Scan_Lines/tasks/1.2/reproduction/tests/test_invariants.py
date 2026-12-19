"""Falsifiable checks of the hard invariants.  Run: .venv/bin/python -m pytest -q tests  (or python tests/test_invariants.py)

1. Measured pixels are returned bit-identically by every reconstructor, on every organizer mask type.
2. Causality: the rows a policy chooses for frame t and the reconstruction of frame t do not change
   when (a) every later frame and (b) every unscanned row of frames <= t is replaced by garbage.
3. Every schedule scans exactly the budgeted number of distinct rows in every frame.
4. The dynamic program is optimal: it matches brute force on small cases, and the oracle's rows
   reproduce the true linear-interpolation error they claim.
5. Edge-following interpolation equals plain linear interpolation when the two rows have no lateral shift.
Uses frames from the calibration split only.
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fillgaps import data, masks, methods, recon, registry, replay as RP, warp  # noqa: E402

CAL = [r["name"] for r in data.images("calib")]
SEQ = data.sequences("calib")["num2/s0"][:8]


def test_measured_pixels_preserved():
    names = [CAL[0], CAL[-1]]
    for name in names:
        g = np.array(data.load(name))
        for mid in masks.SUITE:
            m = masks.make(mid, name, g.shape, base=3)
            if not m.any() or m.all():
                continue
            for mn in ("linear", "bridge2d", "structured"):
                rec, std = methods.get(mn)(np.where(m, np.nan, g), m)
                assert np.array_equal(rec[~m], g[~m]), (mn, mid)
                assert np.isfinite(rec).all() and np.isfinite(std).all() and (std >= 0).all(), (mn, mid)


def _run(frames, names, pol, rec, frac):
    out = RP.replay(frames, names, pol, rec, frac, keep=True)
    return [r["_rows"] for r in out], [r["_recon"] for r in out]


def test_causality_and_budget():
    frames = [np.array(data.load(r["name"])) for r in SEQ]
    names = [r["name"] for r in SEQ]
    rng = np.random.default_rng(0)
    for rn in ("linear", "prev", "fusion", "structured"):
        for pn in ("uniform", "interleaved", "random", "adaptive", "adaptive_hedged"):
            for frac in (0.125, 0.5):
                mk = lambda: (registry.policy_factory(pn)(None), registry.RECONS[rn]())
                rows, recs = _run(frames, names, *mk(), frac)
                H = frames[0].shape[0]
                k = max(2, round(frac * H))
                assert all(len(r) == k == len(set(r.tolist())) for r in rows), (rn, pn, frac)
                # garbage in every unscanned row of every frame, and in every frame after t
                for t in (2, 5):
                    bad = [f.copy() for f in frames]
                    for s in range(len(bad)):
                        if s > t:
                            bad[s] = rng.uniform(0, 65535, bad[s].shape)
                        else:
                            hide = np.ones(H, bool)
                            hide[rows[s]] = False
                            bad[s][hide] = rng.uniform(0, 65535, (hide.sum(), bad[s].shape[1]))
                    rows2, recs2 = _run(bad, names, *mk(), frac)
                    for s in range(t + 1):
                        assert np.array_equal(rows[s], rows2[s]), (rn, pn, frac, s)
                        assert np.array_equal(recs[s], recs2[s]), (rn, pn, frac, s)


def test_dp_optimal_and_oracle_exact():
    rng = np.random.default_rng(1)
    for _ in range(5):
        H, k = 9, 4
        s = rng.uniform(0.1, 3, H)
        C, top, bot = RP.gap_cost_profile(s, 1.0)
        best = min((top[c[0]] + sum(C[a, b] for a, b in zip(c, c[1:])) + bot[c[-1]], c)
                   for c in itertools.combinations(range(H), k))
        rows = RP.dp_rows(C, top, bot, k)
        cost = top[rows[0]] + sum(C[a, b] for a, b in zip(rows, rows[1:])) + bot[rows[-1]]
        assert abs(cost - best[0]) < 1e-9
    X = np.array(data.load(CAL[0]))[:40, :60]
    C, top, bot = RP.gap_cost_gram(X @ X.T)
    for k in (5, 12):
        rows = RP.dp_rows(C, top, bot, k)
        model = top[rows[0]] + sum(C[a, b] for a, b in zip(rows, rows[1:])) + bot[rows[-1]]
        m = masks.rows_mask(X.shape, rows)
        true = ((X - recon.linear(np.where(m, 0.0, X), m)) ** 2).sum()
        assert abs(model - true) <= 1e-6 * max(true, 1.0), (model, true)
        for _ in range(20):                                   # no random row set does better
            r2 = np.sort(rng.choice(X.shape[0], k, replace=False))
            m2 = masks.rows_mask(X.shape, r2)
            assert ((X - recon.linear(np.where(m2, 0.0, X), m2)) ** 2).sum() >= true - 1e-6 * true


def test_warp_reduces_to_linear():
    x = np.linspace(0, 6, 80)
    for A, B in ((np.sin(x) * 100 + 500, np.sin(x) * 100 + 500),      # identical rows
                 (np.full(80, 200.0), np.full(80, 900.0))):           # flat rows at two levels
        obs = np.zeros((7, 80)); obs[0], obs[6] = A, B
        mask = np.ones((7, 80), bool); mask[[0, 6]] = False
        w, done = warp.warp_rows(obs, mask)
        assert done[1:6].all() and np.allclose(w, recon.linear(obs, mask), atol=1e-9)
    # a laterally shifted edge is carried along the shift instead of being cross-faded
    A = (x > 2.0) * 1000.0
    B = (x > 3.0) * 1000.0
    obs = np.zeros((7, 80)); obs[0], obs[6] = A, B
    w, _ = warp.warp_rows(obs, mask)
    truth = (x > 2.5) * 1000.0
    lin = recon.linear(obs, mask)
    assert np.abs(w[3] - truth).mean() < 0.5 * np.abs(lin[3] - truth).mean()


def test_random_rows_are_the_organizer_mask():
    name, H, W = SEQ[0]["name"], 256, 256
    hist = RP.History((H, W))
    rows = RP.RandomRows().choose(0, 64, hist, name)
    stem = Path(name).stem
    rng = np.random.default_rng(masks.cli_seed(stem, "random_rows", 0))
    m = masks.scar.make_mask((H, W), [("random_rows", {"fraction": 0.75})], seed=int(rng.integers(2 ** 32)))
    assert np.array_equal(np.where(~m[:, 0])[0], rows)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
