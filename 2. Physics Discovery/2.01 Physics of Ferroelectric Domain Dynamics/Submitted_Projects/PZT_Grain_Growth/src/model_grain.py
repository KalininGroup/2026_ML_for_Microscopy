"""TDGL with a field factor per grain (B'): dp/dt = L [alpha a(x) (p - p^3) + kappa lap p + m_g beta V(t)].

Physical idea: the tip field is normal to the surface, each grain's polar axis has its own tilt, so only
a share m_g of the field drives switching in grain g (as the Schmid factor sets the driving force of a
martensite variant in a grain). Without orientation data m_g is fitted, not measured.

m_central = 1 by definition (beta carries the overall scale). The top grain is favored from frame 0
and carries no information; it keeps m = 1. Fitted: m_right, m_bottom.

Fit (HH, area curve of each grain, never the pixel maps): with boundaries the grains do not interact
(walls cannot cross a boundary), so one scan over a single beta with m = 1 gives every grain's curve
for every effective field b_g = m_g beta. For each (sigma, ell) the central grain sets beta and each
fitted grain picks its own b_g. Loss: pixel-weighted rms of the grain curves. As in fit A the whole
image must keep 95% of its first frame. The same table, restricted to one b for all grains, is the uniform-field model
(as fit A, on a finer beta grid). The decoupling is checked by a combined run.

Also: fit on frames 1-19, predict 20-38 per grain; the same with a separate grid when walls can cross
boundaries (no boundaries, m_g still per grain); CC with the fitted beta, sigma, ell and m = 1.

Run: python model_grain.py            (simulate, save data/processed/model_grain.npz, print)
     python model_grain.py --plot-only (figures from the saved file)
"""
import itertools
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from load import PROCESSED, ROOT
from model import DT, KEEP, SEEDS, T, WORKERS, Case, baseline_frames, extra_checks, pixel_scores, switching_frame
from tdgl_run import run

BETAS = [0.0025, 0.004, 0.005, 0.006, 0.0075, 0.009, 0.01, 0.0125, 0.015, 0.0175, 0.02, 0.025, 0.03, 0.04]
SIGMAS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
ELLS = [20, 40, 80, 160]
FITTED = ("right", "bottom")
NOGB = dict(sigmas=[0.4, 0.6, 0.8, 1.0], ells=[20, 40], betas=[0.005, 0.0075, 0.01, 0.015],
            m_right=[0.4, 0.55, 0.7, 0.85, 1.0], m_bottom=[0.7, 1.0, 1.5])
ALL, FIRST, LATER = slice(1, None), slice(1, 20), slice(20, None)
OUT = PROCESSED / "model_grain.npz"
if os.environ.get("SMOKE"):          # short check of every code path before the full run
    BETAS, SIGMAS, ELLS = [0.01, 0.015], [0.4], [40]
    NOGB = dict(sigmas=[0.6], ells=[20], betas=[0.0075], m_right=[1.0], m_bottom=[1.0])   # fit A, no boundaries
    SEEDS = range(2)
    OUT = PROCESSED / "model_grain_smoke.npz"


def disorder(c, sigma, ell, seed):
    """Same field as model.Case.simulate."""
    rng = np.random.default_rng(seed)
    w = gaussian_filter(rng.standard_normal(c.gb.shape), ell / c.px)
    return np.exp(sigma * np.clip(w / w.std(), -3, 3))


def simulate(c, bmap, sigma, ell, seed, boundaries=True):
    """bmap: effective beta at each pixel (m_g beta); E = V."""
    a = disorder(c, sigma, ell, seed)
    p0 = np.where(c.favored[0], 1.0, -1.0)
    gb = c.gb if boundaries else np.zeros_like(c.gb)
    p0[gb] = 0.0
    dt = min(DT, 1.6 / (8 * c.kappa + 2 * a.max()))
    return run(p0, gb.astype(np.uint8), np.zeros(p0.shape), c.bias, int(round(T / dt)), dt,
               kappa=c.kappa, a=a, m=np.asarray(bmap, float))


def components(c):
    ids = np.arange(1, c.grain.max() + 1)
    return ids, [c.grain == i for i in ids], np.array([np.sum(c.grain == i) for i in ids])


def grain_curves(c, s):
    _, masks, _ = components(c)
    return np.array([[f[q].mean() for f in s] for q in masks])


def grain_kept(c, s):
    _, masks, _ = components(c)
    return np.array([np.mean(s[0][q] == c.favored[0][q]) for q in masks])


def beta_map(c, b_by_id):
    """b_by_id: effective beta of each component id. Boundary pixels: the nearest grain's value
    (only matters without boundaries)."""
    m = np.zeros(c.gb.shape)
    for i, b in b_by_id.items():
        m[c.grain == i] = b
    if c.gb.any():
        _, (iy, ix) = distance_transform_edt(c.gb, return_indices=True)
        m = m[iy, ix]
    return m


def measured(c):
    _, masks, n = components(c)
    return np.array([[f[q].mean() for f in c.favored] for q in masks]), n


def scan(c):
    grid = list(itertools.product(SIGMAS, ELLS, BETAS))

    def one(q):
        s = simulate(c, np.full(c.gb.shape, q[2]), q[0], q[1], 0)
        return grain_curves(c, s), grain_kept(c, s)

    with ThreadPoolExecutor(WORKERS) as ex:
        out = list(ex.map(one, grid))
    shape = (len(SIGMAS), len(ELLS), len(BETAS))
    cur = np.array([o[0] for o in out]).reshape(*shape, *out[0][0].shape)
    kept = np.array([o[1] for o in out]).reshape(*shape, -1)
    return cur, kept


def select(c, cur, kept, frames, per_grain=True):
    """Best (sigma, ell, beta, b_g). per_grain False: one b for all grains (uniform field).
    As in fit A, the whole image must keep 95% of its first frame; every combination of the fitted
    grains' b is tried, so the constraint is applied exactly."""
    meas, n = measured(c)
    err = np.mean((cur[..., frames] - meas[:, frames]) ** 2, axis=-1) * n            # (S, L, B, G)
    kn = kept * n
    G, B = len(n), len(BETAS)
    fit_idx = [c.grains[g] - 1 for g in FITTED] if per_grain else []
    fixed = [g for g in range(G) if g not in fit_idx]
    e = err[..., fixed].sum(-1)                                                       # (S, L, B)
    k = kn[..., fixed].sum(-1)
    combos = list(itertools.product(range(B), repeat=len(fit_idx)))                   # b index per fitted grain
    best = (np.inf, None)
    for cb in combos:
        ee, kk = e.copy(), k.copy()
        for g, j in zip(fit_idx, cb):
            ee = ee + err[:, :, j, g][..., None]
            kk = kk + kn[:, :, j, g][..., None]
        ee[kk / n.sum() < KEEP] = np.inf
        i = np.unravel_index(np.argmin(ee), ee.shape)
        if ee[i] < best[0]:
            best = (ee[i], (i, cb))
    assert np.isfinite(best[0]), "no parameter set keeps 95% of the first frame"
    (s, l, b), cb = best[1]
    bg = {g + 1: BETAS[b] for g in range(G)}
    for g, j in zip(fit_idx, cb):
        bg[g + 1] = BETAS[j]
    kept_all = sum(kn[s, l, BETAS.index(bg[g + 1]), g] for g in range(G)) / n.sum()
    return {"sigma": SIGMAS[s], "ell": ELLS[l], "beta": BETAS[b], "b": bg, "rms": np.sqrt(best[0] / n.sum()),
            "idx": (s, l, b), "kept": kept_all}


def report(c, cur, kept, sel, name):
    meas, _ = measured(c)
    s, l, _ = sel["idx"]
    m = {g: sel["b"][c.grains[g]] / sel["beta"] for g in c.grains}
    print(f"  {name}: sigma {sel['sigma']}, ell {sel['ell']} nm, beta {sel['beta']} /V, "
          + ", ".join(f"m_{g} {m[g]:.2f}" for g in c.grains) + f"; weighted rms {sel['rms']:.4f}; first frame kept {sel['kept']:.3f}")
    for g in FITTED:
        k = c.grains[g] - 1
        e = np.sqrt(np.mean((cur[s, l, :, k, ALL] - meas[k, ALL]) ** 2, axis=-1))
        print(f"    {g}: rms over all frames by effective beta " +
              " ".join(f"{b}:{x:.3f}" for b, x in zip(BETAS, e)))
    return m


def holdout(c, cur, kept, per_grain):
    meas, n = measured(c)
    sel = select(c, cur, kept, FIRST, per_grain)
    s, l, _ = sel["idx"]
    pred = np.array([cur[s, l, BETAS.index(sel["b"][g + 1]), g] for g in range(len(n))])
    rms = np.sqrt(np.mean((pred[:, LATER] - meas[:, LATER]) ** 2, axis=-1))
    m = {g: sel["b"][c.grains[g]] / sel["beta"] for g in c.grains}
    print(f"  fit 1-19 ({'per grain' if per_grain else 'uniform'}): sigma {sel['sigma']}, ell {sel['ell']}, "
          f"beta {sel['beta']}, " + ", ".join(f"m_{g} {m[g]:.2f}" for g in c.grains)
          + "; rms frames 20-38 " + ", ".join(f"{g} {rms[c.grains[g] - 1]:.3f}" for g in c.grains)
          + "; frame 38 " + ", ".join(f"{g} {pred[c.grains[g] - 1, -1]:.2f}/{meas[c.grains[g] - 1, -1]:.2f}"
                                       for g in c.grains))


def fit_nogb(c):
    """No boundaries: grains interact, so every combination is simulated."""
    q = NOGB
    grid = list(itertools.product(q["sigmas"], q["ells"], q["betas"], q["m_right"], q["m_bottom"]))
    meas, n = measured(c)

    def one(p):
        sg, el, be, mr, mb = p
        bm = {i: be for i in range(1, c.grain.max() + 1)}
        bm[c.grains["right"]], bm[c.grains["bottom"]] = mr * be, mb * be
        s = simulate(c, beta_map(c, bm), sg, el, 0, boundaries=False)
        return grain_curves(c, s), grain_kept(c, s)

    with ThreadPoolExecutor(WORKERS) as ex:
        out = list(ex.map(one, grid))
    loss = np.array([np.sqrt(np.sum(n * np.mean((cu[:, ALL] - meas[:, ALL]) ** 2, -1)) / n.sum())
                     if np.sum(ke * n) / n.sum() >= KEEP else np.inf for cu, ke in out])
    assert np.isfinite(loss).any(), "no parameter set keeps 95% of the first frame"
    order = np.argsort(loss)
    sg, el, be, mr, mb = grid[order[0]]
    print(f"  no boundaries, per grain: sigma {sg}, ell {el}, beta {be}, m_right {mr}, m_bottom {mb}; "
          f"weighted rms {loss[order[0]]:.4f}; next: " + "; ".join(f"{grid[i]} {loss[i]:.4f}" for i in order[1:4]))
    bm = {i: be for i in range(1, c.grain.max() + 1)}
    bm[c.grains["right"]], bm[c.grains["bottom"]] = mr * be, mb * be
    return dict(sigma=sg, ell=el, beta=be, b=bm, rms=loss[order[0]]), np.array(grid), loss


def evaluate(c, bmap, sigma, ell, boundaries, name):
    n = len(c.bias)
    with ThreadPoolExecutor(min(WORKERS, len(SEEDS))) as ex:
        sims = list(ex.map(lambda sd: simulate(c, bmap, sigma, ell, sd, boundaries), SEEDS))
    rows = np.array([pixel_scores(c, switching_frame(s, n)) for s in sims])
    curves = np.array([grain_curves(c, s) for s in sims])
    keep = np.array([c.kept(s) for s in sims])
    last = curves[:, :, -1].mean(0)
    print(f"  {name:30s} balanced accuracy {rows[:, 0].mean():.3f}   rank corr. of frame {rows[:, 1].mean():+.3f} "
          f"({rows[:, 1].min():+.3f} to {rows[:, 1].max():+.3f})   first frame kept {keep.min():.3f}   last frame "
          + ", ".join(f"{g} {last[i - 1]:.2f}" for g, i in c.grains.items()))
    extra_checks(c, sims[0], f"{name}, seed 0")
    return sims[0], curves, rows


def main():
    hh, cc = Case("HH"), Case("CC")
    meas, n = measured(hh)
    print("\nHH grains (component id, pixels, favored first -> last):")
    for g, i in hh.grains.items():
        print(f"  {g}: id {i}, {n[i - 1]}, {meas[i - 1, 0]:.2f} -> {meas[i - 1, -1]:.2f}")
    other = [i for i in range(1, len(n) + 1) if i not in hh.grains.values()]
    for i in other:
        print(f"  unnamed: id {i}, {n[i - 1]}, {meas[i - 1, 0]:.2f} -> {meas[i - 1, -1]:.2f} (m = 1)")

    print(f"\nScan with boundaries: {len(SIGMAS) * len(ELLS) * len(BETAS)} runs")
    cur, kept = scan(hh)
    print("\nFit on all frames, grain curves")
    uni = select(hh, cur, kept, ALL, per_grain=False)
    report(hh, cur, kept, uni, "uniform field (A)")
    grn = select(hh, cur, kept, ALL, per_grain=True)
    m = report(hh, cur, kept, grn, "field per grain (B')")
    print("\nHold-out: fit frames 1-19, test 20-38")
    holdout(hh, cur, kept, False)
    holdout(hh, cur, kept, True)

    # decoupling check: the combined run equals the scan, grain by grain
    s0 = simulate(hh, beta_map(hh, grn["b"]), grn["sigma"], grn["ell"], 0)
    gc = grain_curves(hh, s0)
    si, li, _ = grn["idx"]
    ref = np.array([cur[si, li, BETAS.index(grn["b"][g + 1]), g] for g in range(len(n))])
    print(f"\nDecoupling check: largest difference combined run vs scan {np.abs(gc - ref).max():.2e}")
    assert np.abs(gc - ref).max() < 1e-3

    print(f"\nNo boundaries, per grain: {np.prod([len(v) for v in NOGB.values()])} runs")
    ngb, ngrid, nloss = fit_nogb(hh)

    print("\nTest on HH pixel maps (5 seeds)")
    res = {}
    res["uni"] = evaluate(hh, beta_map(hh, uni["b"]), uni["sigma"], uni["ell"], True, "uniform field, boundaries")
    res["grn"] = evaluate(hh, beta_map(hh, grn["b"]), grn["sigma"], grn["ell"], True, "per grain, boundaries")
    res["ngb"] = evaluate(hh, beta_map(hh, ngb["b"]), ngb["sigma"], ngb["ell"], False,
                          "per grain, no boundaries")
    base = baseline_frames(hh, True)
    bal, rho = pixel_scores(hh, base)
    print(f"  {'distance in grain':30s} balanced accuracy {bal:.3f}   rank corr. of frame {rho:+.3f}")

    print("\nTest on CC frames 0-10 (beta, sigma, ell from HH, m = 1)")
    cres = {}
    for key, p, on in (("grn", grn, True), ("ngb", ngb, False)):
        cres[key] = evaluate(cc, np.full(cc.gb.shape, p["beta"]), p["sigma"], p["ell"], on,
                             f"HH {'per grain' if on else 'no bnd.'} params")
        ar = np.array([[f[cc.valid].mean() for f in s] for s in [cres[key][0]]])[0]
        print("    area seed 0 by frame: " + " ".join(f"{x:.2f}" for x in ar)
              + " | measured " + " ".join(f"{x:.2f}" for x in cc.meas))

    np.savez_compressed(
        OUT, cur=cur, kept=kept, betas=BETAS, sigmas=SIGMAS, ells=ELLS, nogb_grid=ngrid, nogb_loss=nloss,
        **{f"{k}_params": np.array([p["sigma"], p["ell"], p["beta"]]) for k, p in (("uni", uni), ("grn", grn), ("ngb", ngb))},
        **{f"{k}_b": np.array([p["b"][i] for i in range(1, len(n) + 1)]) for k, p in (("uni", uni), ("grn", grn), ("ngb", ngb))},
        **{f"HH_{k}": np.array(v[0]) for k, v in res.items()},
        **{f"HH_{k}_curves": v[1] for k, v in res.items()},
        **{f"HH_{k}_scores": v[2] for k, v in res.items()},
        **{f"CC_{k}": np.array(v[0]) for k, v in cres.items()},
        **{f"CC_{k}_curves": v[1] for k, v in cres.items()},
        **{f"CC_{k}_scores": v[2] for k, v in cres.items()})
    print("\nsaved", OUT.name, "m:", m)


def plot_only():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import originstyle as ls

    z = np.load(OUT)
    hh = Case("HH")
    meas, _ = measured(hh)
    nf = len(hh.bias)

    ls.apply(12)
    names = list(hh.grains)
    fig, ax = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.4), layout="constrained", sharey=True)
    f = np.arange(nf)
    for a, g in zip(ax, names):
        i = hh.grains[g] - 1
        a.plot(f, meas[i], "-s", color=ls.K, label="measured")
        for j, (k, lab, dash) in enumerate((("uni", "uniform field", False), ("grn", "field per grain", False),
                                            ("ngb", "per grain, no boundaries", True)), start=1):
            a.plot(f, z[f"HH_{k}_curves"][:, i].mean(0), "--" if dash else "-", marker=ls.MARKERS[j],
                   color=ls.SERIES[j], mfc="w" if dash else ls.SERIES[j], label=lab)
        a.set(xlabel="Frame")
    ax[0].set_ylabel("Favored area fraction")
    lo, hi = ax[0].get_ylim()
    ax[0].set_ylim(lo, hi + 0.3 * (hi - lo))
    ax[0].legend(loc="upper left")
    for a, t in zip(ax, [f"({chr(97 + k)}) {g}" for k, g in enumerate(names)]):
        ls.label(a, t, x=0.75)
    fig.savefig(ROOT / "figures" / "model_grain_curves.png", dpi=200)
    plt.close(fig)

    plt.rcParams.update({"font.family": "Arial", "font.size": 13})
    km = np.where(hh.cls == 1, hh.k, np.where(hh.cls == 2, nf, -1))
    panels = [("Measured", km), ("Distance in grain", baseline_frames(hh, True)),
              ("Uniform field", switching_frame(z["HH_uni"], nf)),
              ("Field per grain", switching_frame(z["HH_grn"], nf)),
              ("Per grain, no boundaries", switching_frame(z["HH_ngb"], nf))]
    fig, ax = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 5.6), layout="constrained")
    ext = [0, hh.gb.shape[1] * hh.px / 1000, 0, hh.gb.shape[0] * hh.px / 1000]
    kw = dict(origin="lower", extent=ext, interpolation="nearest")
    for a, (t, k) in zip(ax, panels):
        k = np.where(hh.eligible, k, -1)
        bg = np.where(hh.gb, 2, np.where(k < 0, 0, np.where(k >= nf, 1, np.nan)))
        a.imshow(bg, cmap=ListedColormap(["#e6e6e6", "#000000", "#d62728"]), vmin=0, vmax=2, **kw)
        im = a.imshow(np.where((k > 0) & (k < nf), hh.bias[np.clip(k, 0, nf - 1)], np.nan), cmap="viridis",
                      vmin=hh.bias.min(), vmax=hh.bias.max(), **kw)
        a.set(title=t, xlabel="x (µm)")
    ax[0].set_ylabel("y (µm)")
    fig.colorbar(im, ax=ax[-1], label="Switching bias (V)")
    fig.legend(handles=[Patch(color="#e6e6e6", label="Favored at start or unclear"),
                        Patch(color="#000000", label="Not switched"),
                        Patch(color="#d62728", label="Grain boundary")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.get_layout_engine().set(h_pad=0.15)
    fig.savefig(ROOT / "figures" / "model_grain_maps.png", dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    plot_only() if "--plot-only" in sys.argv else main()
