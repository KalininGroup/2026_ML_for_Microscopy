"""TDGL model of HH and CC with the measured first frame and grain boundaries as input.

Model (solver/tdgl.c): dp/dt = L [alpha a(x) (p - p^3) + kappa lap p + beta V(t)], alpha = L = 1,
p(x, 0) = measured first frame (+1 favored, -1 unfavored). Grain boundaries (clear lines, widened to
3 pixels) cut the gradient coupling, so walls cannot cross them. Disorder: a(x) = exp(sigma w(x)),
w a Gaussian field with unit variance and correlation length ell, cut at +-3. It changes the well depth, so it pins
walls without favouring either sign. (A random field h(x) was tried first: the fit chose an amplitude
above the coercive field and the first frame was not kept; see NOTES.md.) Fixed: wall width xi = sqrt(kappa / alpha) = 29 nm
(1.5 HH pixels), time per frame T = 50.

Fitted on HH frames 1-19, area only: beta, sigma, ell, separately with and without boundaries.
Parameter sets that keep less than 95% of the measured first frame are excluded.
Option --fit all: fit the area of all HH frames, on a wider grid (outputs with suffix _all); then
only the pixel maps and CC remain as tests.
Tested on what the fit did not use: HH frames 20-38, which pixels switch and when, and CC frames 0-10
with the same parameters in physical units.
Baselines: pixels switch in order of distance to the favored area of the first frame (straight-line,
or within the same grain), with the number per frame taken from the measured area curve.
"""
import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label
from scipy.stats import spearmanr

import originstyle as ls
from load import PROCESSED, ROOT
from microstructure_stats import GRAINS, SETS, series
from switching import fit_single_step
from tdgl_run import run

XI_NM, T, DT = 29.4, 50.0, 0.04
KEEP = 0.95
MODES = {   # frames used in the fit, grid of beta (1/V), sigma, ell (nm), output suffix
    "first": dict(fit=slice(1, 20), betas=[0.01, 0.015, 0.02, 0.03, 0.04, 0.06], sigmas=[0.2, 0.4, 0.6, 0.8],
                  ells=[20, 60, 120], suffix=""),
    "all": dict(fit=slice(1, None), betas=[0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04],
                sigmas=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2], ells=[20, 40, 80, 160], suffix="_all"),
}
MODE = MODES["first"]
WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", 16))
SEEDS = range(5)


class Case:
    def __init__(self, tag):
        r, h, k, cls, bias, px, lab, favored = series(tag)
        self.tag, self.bias, self.px, self.cls, self.k = tag, bias, px * 1000, cls, k   # px in nm
        self.favored = favored
        self.gb = binary_dilation(np.isin(lab, list(next(iter(SETS[tag].values())))), np.ones((3, 3)))
        self.valid = ~self.gb
        self.grain, _ = label(~self.gb)
        self.grains = {g: self.grain[int(y * 1000 / self.px), int(x * 1000 / self.px)]
                       for g, (x, y) in GRAINS[tag].items()}
        assert len(set(self.grains.values())) == len(self.grains) and 0 not in self.grains.values(), \
            f"{tag}: grains are not closed off by the boundaries {self.grains}"
        self.meas = np.array([f[self.valid].mean() for f in favored])
        self.kappa = (XI_NM / self.px) ** 2
        self.eligible = np.isin(cls, [1, 2]) & self.valid      # clear, unfavored at the start

    def simulate(self, beta, sigma, ell_nm, seed, boundaries=True):
        rng = np.random.default_rng(seed)
        w = gaussian_filter(rng.standard_normal(self.gb.shape), ell_nm / self.px)
        p0 = np.where(self.favored[0], 1.0, -1.0)
        gb = self.gb if boundaries else np.zeros_like(self.gb)
        p0[gb] = 0.0
        a = np.exp(sigma * np.clip(w / w.std(), -3, 3))
        dt = min(DT, 1.6 / (8 * self.kappa + 2 * a.max()))     # explicit Euler limit is 2
        return run(p0, gb.astype(np.uint8), np.zeros(p0.shape), beta * self.bias,
                   int(round(T / dt)), dt, kappa=self.kappa, a=a)

    def kept(self, s):
        """Share of pixels whose state at the end of frame 0 equals the measured first frame."""
        return np.mean(s[0][self.valid] == self.favored[0][self.valid])

    def area(self, s):
        return np.array([f[self.valid].mean() for f in s])


def switching_frame(stack, n):
    """Frame from which a pixel stays favored (fit as for the measurement); n = never."""
    k, _, _ = fit_single_step(stack)
    k = np.where(stack[0], 0, k)
    return np.where(k == 0, 0, k)


def pixel_scores(c, k_model):
    """Among clear, initially unfavored pixels: balanced accuracy of 'switched by the end' and
    rank correlation of the switching frame (never = n)."""
    n = len(c.bias)
    e = c.eligible
    km = np.where(c.cls == 1, c.k, n)[e]
    ks = np.minimum(k_model, n)[e]
    ks = np.where(ks == 0, 1, ks)          # model pixels that flip at once count as frame 1
    yes_m, yes_s = km < n, ks < n
    bal = 0.5 * (np.mean(yes_s[yes_m]) + np.mean(~yes_s[~yes_m]))
    return bal, spearmanr(km, ks)[0]


def baseline_frames(c, within_grain):
    """Switching frame from distance to the first-frame favored area, measured area per frame."""
    fav0 = c.favored[0] & c.valid
    if within_grain:
        d = np.full(c.gb.shape, np.inf)
        for g in range(1, c.grain.max() + 1):
            q = c.grain == g
            if (fav0 & q).any():
                d[q] = distance_transform_edt(~(fav0 & q))[q]
    else:
        d = distance_transform_edt(~fav0)
    n = len(c.bias)
    e = c.eligible
    order = np.argsort(d[e], kind="stable")
    switched = np.where(c.cls == 1, c.k, n)[e]
    counts = np.array([np.sum(switched == f) for f in range(1, n)])
    k = np.full(e.sum(), n)
    start = 0
    for f, m in enumerate(counts, start=1):
        idx = order[start:start + m]
        k[idx[np.isfinite(d[e][idx])]] = f
        start += m
    out = np.full(c.gb.shape, n)
    out[e] = k
    return out


def fit(c, boundaries):
    grid = list(itertools.product(MODE["betas"], MODE["sigmas"], MODE["ells"]))
    fit_ = MODE["fit"]
    with ThreadPoolExecutor(WORKERS) as ex:
        sims = list(ex.map(lambda q: c.simulate(*q, seed=0, boundaries=boundaries), grid))
    kept = np.array([c.kept(s) for s in sims])
    loss = np.array([np.sqrt(np.mean((c.area(s)[fit_] - c.meas[fit_]) ** 2)) for s in sims])
    print(f"  first frame kept: {np.mean(kept >= KEEP):.2f} of the parameter sets")
    loss[kept < KEEP] = np.inf
    best = int(np.argmin(loss))
    order = np.argsort(loss)
    print(f"  fit {'with' if boundaries else 'without'} boundaries: best beta {grid[best][0]}, sigma {grid[best][1]}, "
          f"ell {grid[best][2]} nm, rms {loss[best]:.4f}, first frame kept {kept[best]:.3f}; next: "
          + "; ".join(f"{grid[i]} {loss[i]:.4f}" for i in order[1:4]))
    return grid[best], loss[best]


def evaluate(c, params, boundaries, label_):
    n = len(c.bias)
    with ThreadPoolExecutor(min(WORKERS, len(SEEDS))) as ex:
        sims = list(ex.map(lambda s: c.simulate(*params, seed=s, boundaries=boundaries), SEEDS))
    areas = np.array([c.area(s) for s in sims])
    rows = []
    for s in sims:
        km = switching_frame(s, n)
        bal, rho = pixel_scores(c, km)
        assert c.kept(s) > 0.9, c.kept(s)
        test = slice(20, n) if (n > 20 and MODE["suffix"] == "") else slice(1, n)
        rms = np.sqrt(np.mean((c.area(s)[test] - c.meas[test]) ** 2))
        rows.append((rms, bal, rho))
    rows = np.array(rows)
    what = "fitted frames" if (c.tag == "HH" and MODE["suffix"]) else "test frames"
    print(f"  {label_:24s} area rms ({what}) {rows[:, 0].mean():.3f}   balanced accuracy {rows[:, 1].mean():.3f} "
          f"(seeds {rows[:, 1].min():.3f}-{rows[:, 1].max():.3f})   rank corr. of frame {rows[:, 2].mean():+.3f} "
          f"({rows[:, 2].min():+.3f} to {rows[:, 2].max():+.3f})")
    return sims, areas, rows


def extra_checks(c, s, name):
    """Time effect, new patches, grains without favored domains."""
    n = len(c.bias)
    k = switching_frame(s, n)
    sw = (k > 0) & (k < n) & c.valid
    prev_max = np.r_[-np.inf, np.maximum.accumulate(c.bias)[:-1]]
    not_new = c.bias <= prev_max
    eight = np.ones((3, 3))
    joined = total = 0
    for i in range(1, n):
        new = sw & (k == i)
        before = s[i - 1] & c.valid
        comp, nc = label(new, eight)
        touch = np.unique(comp[binary_dilation(before, eight) & new])
        cnt = np.bincount(comp.ravel(), minlength=nc + 1)
        joined += cnt[touch[touch > 0]].sum()
        total += new.sum()
    grains = ", ".join(f"{g} {s[0][c.grain == i].mean():.2f}->{s[-1][c.grain == i].mean():.2f}"
                       for g, i in c.grains.items())
    print(f"  {name}: switched at bias not above earlier maximum {not_new[k[sw]].mean():.2f}; "
          f"new area connected to old {joined / max(total, 1):.3f}; favored by grain {grains}")


def maps(cases, results):
    plt.rcParams.update({"font.family": "Arial", "font.size": 13})
    fig, ax = plt.subplots(len(cases), 4, figsize=(17, 4.6 * len(cases)), layout="constrained")
    cmap = plt.get_cmap("viridis").copy()
    for row, c in zip(ax, cases):
        n = len(c.bias)
        ext = [0, c.gb.shape[1] * c.px / 1000, 0, c.gb.shape[0] * c.px / 1000]
        kw = dict(origin="lower", extent=ext, interpolation="nearest")
        km = np.where(c.cls == 1, c.k, np.where(c.cls == 2, n, -1))
        panels = [km, results[c.tag]["base"], *(switching_frame(results[c.tag][b][0][0], n) for b in ("gb", "nogb"))]
        for a, k in zip(row, panels):
            k = np.where(c.eligible, k, -1)
            bg = np.where(c.gb, 2, np.where(k < 0, 0, np.where(k >= n, 1, np.nan)))
            a.imshow(bg, cmap=ListedColormap(["#e6e6e6", "#000000", "#d62728"]), vmin=0, vmax=2, **kw)
            im = a.imshow(np.where((k > 0) & (k < n), c.bias[np.clip(k, 0, n - 1)], np.nan), cmap=cmap,
                          vmin=c.bias.min(), vmax=c.bias.max(), **kw)
            a.set_xlabel("x (µm)")
        row[0].set_ylabel("y (µm)")
        fig.colorbar(im, ax=row[-1], label="Switching bias (V)")
    for a, t in zip(ax[0], ["Measured", "Distance in grain", "TDGL, boundaries", "TDGL, no boundaries"]):
        a.set_title(t)
    fig.legend(handles=[Patch(color="#e6e6e6", label="Favored at start or unclear"),
                        Patch(color="#000000", label="Not switched"),
                        Patch(color="#d62728", label="Grain boundary")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(ROOT / "figures" / f"model_maps{MODE['suffix']}.png", dpi=150)
    plt.close(fig)


def curves(cases, results):
    ls.apply(12)
    fig, ax = plt.subplots(1, len(cases), figsize=(6 * len(cases), 4.6), layout="constrained")
    for a, c in zip(ax, cases):
        f = np.arange(len(c.bias))
        a.plot(f, c.meas, "-s", color=ls.K, label="measured")
        for j, (b, name) in enumerate((("gb", "boundaries"), ("nogb", "no boundaries")), start=1):
            ar = results[c.tag][b][1]
            a.plot(f, ar.mean(0), "--" if j == 2 else "-", marker=ls.MARKERS[j], color=ls.SERIES[j],
                   mfc="w" if j == 2 else ls.SERIES[j], label=f"TDGL, {name}")
        if c.tag == "HH" and not MODE["suffix"]:
            a.axvline(19.5, **ls.REF)
        a.set(xlabel="Frame", ylabel="Favored area fraction")
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + 0.25 * (hi - lo))
        a.legend(loc="upper left", ncol=1)
    for a, t in zip(ax, ("(a) HH", "(b) CC")):
        ls.label(a, t, x=0.75)
    fig.savefig(ROOT / "figures" / f"model_curves{MODE['suffix']}.png", dpi=200)
    plt.close(fig)


def main(refit=True):
    hh, cc = Case("HH"), Case("CC")
    print(f"\nkappa HH {hh.kappa:.2f}, CC {cc.kappa:.2f} (xi = {XI_NM} nm); steps per frame {int(round(T / DT))}")
    results = {"HH": {}, "CC": {}}
    params = {}
    print(f"\nFit on HH frames {MODE['fit'].start}-{MODE['fit'].stop or len(hh.bias)} (area fraction only)")
    saved = PROCESSED / f"model_params{MODE['suffix']}.npz"
    if refit or not saved.exists():
        for b, on in (("gb", True), ("nogb", False)):
            params[b], _ = fit(hh, on)
        np.savez(saved, **params)
    else:
        params = {b: tuple(v) for b, v in np.load(saved).items()}
        print("  parameters from", saved.name, params)
    for c in (hh, cc):
        print(f"\nTest on {c.tag}")
        for b, on in (("gb", True), ("nogb", False)):
            results[c.tag][b] = evaluate(c, params[b], on, f"TDGL {'with' if on else 'without'} boundaries")
        for wg in (True, False):
            k = baseline_frames(c, wg)
            bal, rho = pixel_scores(c, k)
            name = "distance in grain" if wg else "distance"
            print(f"  {name:24s} balanced accuracy {bal:.3f}   rank corr. of frame {rho:+.3f}  (uses the measured area per frame)")
            if wg:
                results[c.tag]["base"] = k
        for b in ("gb", "nogb"):
            extra_checks(c, results[c.tag][b][0][0], f"TDGL {b}, seed 0")
    saved = {f"{t}_{b}": np.array(results[t][b][0][0]) for t in results for b in ("gb", "nogb")}
    saved |= {f"{t}_{b}_areas": results[t][b][1] for t in results for b in ("gb", "nogb")}
    np.savez_compressed(PROCESSED / f"model_results{MODE['suffix']}.npz", **saved,
                        params_gb=params["gb"], params_nogb=params["nogb"])
    maps((hh, cc), results)
    curves((hh, cc), results)


def plot_only():
    """Figures from the saved results (seed 0 maps, area curves of all seeds), without simulating."""
    z = np.load(PROCESSED / f"model_results{MODE['suffix']}.npz")
    cases = Case("HH"), Case("CC")
    results = {c.tag: {b: ([z[f"{c.tag}_{b}"]], z[f"{c.tag}_{b}_areas"], None) for b in ("gb", "nogb")}
               for c in cases}
    for c in cases:
        results[c.tag]["base"] = baseline_frames(c, True)
    maps(cases, results)
    curves(cases, results)


if __name__ == "__main__":
    import sys
    if "--fit" in sys.argv:
        MODE.update(MODES[sys.argv[sys.argv.index("--fit") + 1]])
    print("fit mode:", MODE)
    if "--plot-only" in sys.argv:
        plot_only()
    else:
        main(refit="--reuse" not in sys.argv)
