"""Does a creep law v = v0 exp[-(V0/V)^mu] describe the HH wall motion? No simulation, measured frames only.

Displacement per frame: d_i = (area switched in frame i) / (length of mobile wall before frame i).
Mobile wall = edges between favored pixels and clear, not yet switched pixels of the same grain (length from
edge counts times pi/4, the isotropic correction). Switching frames come from the single-step fit, so
flicker of a pixel between frames does not count as motion. Scan time is constant (about 350 s per frame; 474 s between frames 0 and 1).

1. Same bias, later visit: does d depend on bias alone?
2. ln d = c - (V0/V)^mu - g H, with H = 0 (bias only) or a history term (displacement so far / log frame).
   Compared by leaving out blocks of frames; mu from its profile, with a block bootstrap of the residuals.
3. Frame-to-frame changes: ln(d_i / d_i-1) against the bias step, which removes slow changes.
4. The same numbers for the TDGL runs (seed 0) and for other smoothing / agreement settings.
5. Bias below the earlier maximum: does the wall still move, and is that above the read noise? Noise floor =
   pixels that the same step fit sees switching the other way (favored to unfavored) in the same frames.
6. Grains: does scaling V by the field factors of model_grain.py bring the grains together, and better than
   a separate speed prefactor per grain?

Run: python creep.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import originstyle as ls
from load import PROCESSED, ROOT
from microstructure_stats import series
from model import Case, switching_frame
from switching import classify, fit_single_step

MUS = np.round(np.arange(0.1, 4.01, 0.1), 2)
BLOCK, NBOOT = 5, 500


def wall_length(inside, outside, px):
    n = 0
    for a, b in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
        n += np.sum(inside[a] & outside[b]) + np.sum(inside[b] & outside[a])
    return np.pi / 4 * px * n


def displacement(k, start, eligible, px, n, region):
    """k: switching frame (n = never). Returns d (nm) and wall length (nm) for frames 1..n-1."""
    d, length = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(1, n):
        done = start | (eligible & (k < i))
        length[i] = wall_length(done & region, eligible & ~done & region, px)
        d[i] = np.sum(eligible & (k == i) & region) * px ** 2 / length[i]
    return d, length


def design(V, H, mu):
    cols = [np.ones_like(V), -(V / 5.0) ** -mu]
    if H is not None:
        cols.append(-H)
    return np.stack(cols, 1)


def fit(V, y, H, mus=MUS):
    """Least squares at each mu with barrier >= 0. Returns best mu, coefficients, rms."""
    best = None
    for mu in mus:
        X = design(V, H, mu)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        if b[1] < 0:                       # velocity must not fall with bias
            Z = np.delete(X, 1, 1)
            q = np.linalg.lstsq(Z, y, rcond=None)[0]
            b = np.insert(q, 1, 0.0)
        r = np.sqrt(np.mean((y - X @ b) ** 2))
        if best is None or r < best[2] - 1e-12:
            best = (mu, b, r)
    return best


def left_out(V, y, H):
    err = np.empty_like(y)
    for s in range(0, len(y), BLOCK):
        t = np.zeros(len(y), bool)
        t[s:s + BLOCK] = True
        mu, b, _ = fit(V[~t], y[~t], None if H is None else H[~t])
        err[t] = y[t] - design(V[t], None if H is None else H[t], mu) @ b
    return np.sqrt(np.mean(err ** 2))


def bootstrap_mu(V, y, H, rng):
    mu, b, _ = fit(V, y, H)
    f = design(V, H, mu) @ b
    res = y - f
    out = []
    for _ in range(NBOOT):
        idx = np.concatenate([np.arange(s, s + BLOCK) % len(y) for s in rng.integers(0, len(y), len(y) // BLOCK + 1)])
        out.append(fit(V, f + res[idx[:len(y)]], H)[0])
    return np.percentile(out, [5, 95])


def analyse(V, d, name, full=False):
    """V, d for frames 1..n-1."""
    y = np.log(d)
    frame = np.arange(1, len(V) + 1)
    H1 = np.r_[0, np.cumsum(d)[:-1]] / 100        # displacement so far, 0.1 um
    histories = {"bias only": None, "bias + displacement so far": H1, "bias + log frame": np.log(frame)}
    const = np.array([y[i] - np.delete(y, np.s_[i - i % BLOCK:i - i % BLOCK + BLOCK]).mean() for i in range(len(y))])
    dy, dV = np.diff(y), np.diff(V)
    slope = np.polyfit(dV, dy, 1)[0]
    r = np.corrcoef(V, y)[0, 1]
    print(f"{name}: corr(ln d, V) {r:+.2f}; steps: corr {np.corrcoef(dV, dy)[0, 1]:+.2f}, d ln d / dV {slope:+.2f} per V")
    if full:
        rng = np.random.default_rng(0)
        print(f"   {'constant':28s} rms left out {np.sqrt(np.mean(const ** 2)):.3f}")
        for label, H in histories.items():
            mu, b, rms = fit(V, y, H)
            lo, hi = bootstrap_mu(V, y, H, rng)
            print(f"   {label:28s} rms left out {left_out(V, y, H):.3f}, fitted {rms:.3f}; mu {mu:.1f} "
                  f"(90% {lo:.1f} to {hi:.1f}), barrier at 5 V {b[1]:.2f}" + (f", history {b[2]:.2f}" if H is not None else ""))
            print("      fitted rms at mu 0.2/0.5/1/2/4: " + " ".join(f"{fit(V, y, H, [m])[2]:.3f}" for m in (0.2, 0.5, 1, 2, 4)))
    return slope


def reverse_frame(favored):
    """Frame of the best single step from favored to unfavored."""
    return fit_single_step(~favored)[0]


def revisits(V, d):
    print("   visits to the same bias (nm/frame): "
          + "; ".join(f"{v:g} V " + ", ".join(f"{x:.1f}" for x in d[V == v]) for v in np.unique(V) if np.sum(V == v) > 1))
    ratio = [d[V == v][-1] / d[V == v][0] for v in np.unique(V) if np.sum(V == v) > 1]
    print(f"   last visit / first visit: median {np.median(ratio):.2f}, range {min(ratio):.2f} to {max(ratio):.2f} (n = {len(ratio)})")


def main():
    c = Case("HH")
    n, V = len(c.bias), c.bias[1:]
    start = c.favored[0] & c.valid
    k = np.where(c.cls == 1, c.k, n)

    def motion(k_, start_, el_, region=None):
        return displacement(k_, start_, el_, c.px, n, c.valid if region is None else region)

    d, length = motion(k, start, c.eligible)
    d, length = d[1:], length[1:]
    print(f"\nHH displacement {d.min():.1f} to {d.max():.1f} nm/frame (pixel {c.px:.1f} nm); wall {length[0] / 1000:.0f} to {length.min() / 1000:.0f} um")
    analyse(V, d, "measured", full=True)
    revisits(V, d)
    print("\nOther settings")
    r = series("HH")[0]
    for sig, agree in ((0, 0.9), (2, 0.9), (1, 0.85), (1, 0.95)):
        kk, _, cls, fav = classify(r, sig, agree)
        dd = motion(np.where(cls == 1, kk, n), fav[0] & c.valid, np.isin(cls, [1, 2]) & c.valid)[0][1:]
        analyse(V, dd, f"smoothing {sig}, agreement {agree}")
        revisits(V, dd)

    print("\nTDGL, same analysis")
    z = np.load(PROCESSED / "model_grain.npz")
    sim = {}
    for tag, name in (("uni", "uniform field"), ("grn", "field per grain")):
        s = z[f"HH_{tag}"]
        ks = switching_frame(s, n)
        sim[tag] = motion(ks, s[0] & c.valid, c.valid & ~s[0])[0][1:]
        dd = sim[tag]
        print(f"{name}: " + " ".join(f"{x:.1f}" for x in dd))
        ok = dd > 0
        if ok.all():
            analyse(V, dd, name)
        revisits(V, np.maximum(dd, 1e-9))

    print("\nBias at least 0.5 V below the earlier maximum, frames 22-31 (8.5, 8, 7.5, 8, 8.5, 9, ... V; maximum 9 V)")
    old = np.array([i for i in range(22, 32) if c.bias[i] < c.bias[:i].max()])
    print("   frames", old, "bias", c.bias[old])
    back = np.array([np.sum((c.cls == 4) & c.valid & (reverse_frame(c.favored) == i)) for i in range(1, n)]) * c.px ** 2 / length
    for name, dd in (("measured", d), ("noise floor", back), ("uniform field", sim["uni"]), ("field per grain", sim["grn"])):
        print(f"   {name:16s} mean {dd[old - 1].mean():.2f} nm/frame (min {dd[old - 1].min():.2f}, max {dd[old - 1].max():.2f})")

    print("\nGrains (frames 1-19; later the bottom grain has under 5 um of wall)")
    m = dict(central=1.0, right=0.36, bottom=0.70)
    grains = {g: motion(k, start, c.eligible, c.grain == i) for g, i in c.grains.items()}
    for g, (dg, lg) in grains.items():
        print(f"   {g:8s} m {m[g]:.2f}: mean d {np.nansum(dg[1:20] * lg[1:20]) / np.nansum(lg[1:20]):.1f} nm/frame, "
              f"corr(ln d, V) {np.corrcoef(np.log(dg[1:20]), c.bias[1:20])[0, 1]:+.2f}")
    for what, f in (("V", dict.fromkeys(m, 1.0)), ("m V", m)):
        x = np.concatenate([f[g] * c.bias[1:20] for g in grains])
        y = np.concatenate([np.log(grains[g][0][1:20]) for g in grains])
        h = np.concatenate([np.log(np.arange(1, 20)) for _ in grains])
        mu, b, rms = fit(x, y, h)
        print(f"   one law for all grains in {what}: rms of ln d {rms:.2f} (mu {mu:.1f}); spread of ln d {y.std():.2f}")

    offset = np.concatenate([np.full(19, j) for j in range(len(grains))])
    x = np.concatenate([c.bias[1:20] for _ in grains])
    best = min(np.sqrt(np.mean((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2)) for X in
               (np.column_stack([(offset == j) for j in range(3)] + [-(x / 5) ** -mu, -h]).astype(float) for mu in MUS))
    print(f"   one law in V with a speed prefactor per grain: rms of ln d {best:.2f}")

    ls.apply(12)
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")
    f = np.arange(1, n)
    ax[0].plot(f, d, "-s", color=ls.K, label="measured")
    ax[0].plot(f, sim["grn"], "-o", color=ls.R, label="TDGL, per grain")
    ax[0].set(xlabel="Frame", ylabel="Wall displacement (nm/frame)", ylim=(0, None))
    ax[0].legend()
    visit = np.array([np.sum(V[:i + 1] == V[i]) for i in range(len(V))])
    for j, (q, name) in enumerate(((visit == 1, "first visit"), (visit == 2, "second visit"), (visit >= 3, "later visits"))):
        o = np.argsort(V[q], kind="stable")
        ax[1].plot(V[q][o], d[q][o], "so^"[j], color=(ls.K, ls.R, ls.B)[j], label=name)
    ax[1].set(xlabel="Bias (V)", ylabel="Wall displacement (nm/frame)", ylim=(0, None))
    ax[1].legend()
    ls.save(fig, str(ROOT / "figures" / "hh_wall_displacement"))


if __name__ == "__main__":
    main()
