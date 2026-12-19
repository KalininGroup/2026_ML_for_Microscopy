"""Checks of the score: known truth, controlled damage, and use as a reward."""
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.ndimage import grey_dilation, laplace
from scipy.stats import spearmanr

from afm_trust import WEIGHTS, level, plane_level, score, tip_check
from simulate import DEFECTS, LADDER, scan, surface


def simple_rivals(f):
    """Usual single-image quality numbers, for comparison."""
    z = level(f)
    c = np.corrcoef(z[:-1].ravel(), z[1:].ravel())[0, 1]
    return {"roughness (Sq)": z.std(), "sharpness (Laplacian)": laplace(z).var(),
            "line-to-line correlation": c}


def fidelity(f, truth, lines_fixed=False):
    """Correlation of the trace with the true surface: the answer the score must guess."""
    fix = level if lines_fixed else plane_level
    return np.corrcoef(fix(f).ravel(), fix(truth).ravel())[0, 1]


def damage_ladder(seeds=5, n=256):
    """Make one defect worse step by step. The score should fall every time."""
    rows = []
    for d in DEFECTS:
        for s in range(seeds):
            z = surface(n, rng=s)
            for i, v in enumerate(LADDER[d]):
                f, b = scan(z, **{"noise": 0.02, d: v}, lag_px=0, rng=100 + s)
                rows.append({"defect": d, "seed": s, "level": i, "score": score(f, b)["score"]})
    t = pd.DataFrame(rows)
    rho = t.groupby(["defect", "seed"]).apply(lambda g: spearmanr(g.level, -g.score).statistic, include_groups=False)
    return t, rho.groupby("defect").mean()


def mixed_test(count=300, n=256, seed=101, max_lag=0.0):
    """Random mixtures of defects and surfaces. Does each number rank the images by true fidelity?

    The scans are new, but they come from the simulator on which the weights were set (seed 1).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        z = surface(n, rms=rng.uniform(0.05, 0.4), corr_px=np.exp(rng.uniform(np.log(1.5), np.log(50))), rng=rng)
        rms = z.std()
        on = rng.random(6) < 0.4
        kw = {"noise": rms * 10 ** rng.uniform(-1.5, 0.7), "blunt_tip": on[1] * rng.uniform(1, 10),
              "line_jumps": on[2] * rms * rng.uniform(0.2, 4), "scars": int(on[3] * rng.integers(3, 60)),
              "interference": on[4] * rms * rng.uniform(0.2, 3), "slow_feedback": on[5] * rng.uniform(1, 25)}
        lag = rng.uniform(-max_lag, max_lag) if max_lag else 0.0
        f, b = scan(z, **kw, lag_px=lag, rng=rng)
        truth = shift(z, lag / 2) if max_lag else z
        r = score(f, b)
        rows.append({"fidelity": fidelity(f, truth), "fidelity_lines_fixed": fidelity(f, truth, True),
                     "trust score": r["score"], **simple_rivals(f), **{f"part_{k}": v for k, v in r["parts"].items()}})
    t = pd.DataFrame(rows)
    names = ["trust score", *simple_rivals(f)]
    rho = pd.DataFrame({k: t[names].apply(lambda c: spearmanr(c, t[k]).statistic) for k in TRUTHS})
    return t, rho.sort_values("fidelity", ascending=False)


TRUTHS = ["fidelity", "fidelity_lines_fixed"]


def shift(z, d):
    n = z.shape[1]
    return np.fft.irfft(np.fft.rfft(z, axis=1) * np.exp(-2j * np.pi * np.fft.rfftfreq(n) * d), n, axis=1)


def ablation(t):
    """What each part brings: rank correlation with the truth when it is removed, or used alone."""
    parts = t[[f"part_{k}" for k in WEIGHTS]].clip(lower=1e-3).rename(columns=lambda c: c[5:])
    logs, w = np.log(parts), pd.Series(WEIGHTS)
    versions = {"full score": logs @ w}
    versions |= {f"without {k}": logs.drop(columns=k) @ w.drop(k) for k in WEIGHTS}
    versions |= {f"{k} alone": logs[k] for k in ("agreement", "resolution", "continuity")}
    return pd.DataFrame({k: {n: spearmanr(v, t[k]).statistic for n, v in versions.items()} for k in TRUTHS})


def gain_interval(t, rival="line-to-line correlation", draws=2000, seed=0):
    """95% bootstrap interval of (score - rival) in rank correlation."""
    rng, out = np.random.default_rng(seed), {}
    for k in TRUTHS:
        a = t[["trust score", rival, k]].to_numpy()
        d = []
        for _ in range(draws):
            s = a[rng.integers(0, len(a), len(a))]
            d.append(spearmanr(s[:, 0], s[:, 2]).statistic - spearmanr(s[:, 1], s[:, 2]).statistic)
        full = spearmanr(a[:, 0], a[:, 2]).statistic - spearmanr(a[:, 1], a[:, 2]).statistic
        out[k] = {"gain": full, "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5)}
    return pd.DataFrame(out).T


def paired_interval(a, b, draws=10000, seed=0):
    """Mean of a - b over samples, with a 95% bootstrap interval."""
    d, rng = np.asarray(a) - np.asarray(b), np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (draws, len(d)))].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


# ---------------------------------------------------------------- real scans, damaged on purpose
DAMAGE = ("noise", "line_jumps", "scars", "interference", "slow_feedback")


def damage_real(r, kind, strength, rng=None):
    """Add a defect to an aligned real scan (result of score). strength is in units of its own roughness."""
    rng = np.random.default_rng(rng)
    f, b = (a.copy() for a in r["images"])
    h, n = f.shape
    s = f.std()
    if kind == "noise":
        f += strength * s * rng.standard_normal(f.shape); b += strength * s * rng.standard_normal(b.shape)
    elif kind == "line_jumps":
        j = rng.normal(0, strength * s, (h, 1)); f += j; b += j
    elif kind == "scars":
        for a in (f, b):
            for _ in range(int(strength * h * 0.1)):
                y, x0 = rng.integers(1, h - 1), rng.integers(0, n * 3 // 4)
                a[y, x0:x0 + rng.integers(n // 8, n // 2)] += rng.choice([-1, 1]) * 8 * s
    elif kind == "interference":
        x, ph = np.arange(n), np.cumsum(rng.normal(0.7, 0.05, 2 * h))
        f += strength * s * np.sin(2 * np.pi * x / 23 + ph[::2, None])
        b += strength * s * np.sin(-2 * np.pi * x / 23 + ph[1::2, None])
    elif kind == "slow_feedback":                       # surface part is smeared, noise of each pass is kept
        m = (f + b) / 2
        k = np.exp(-np.arange(n) / (strength * r["corr_along_px"])); K = np.fft.rfft(k / k.sum())
        M = np.fft.rfft(m, axis=1)
        f = np.fft.irfft(M * K, n, axis=1) + (f - m)
        b = np.fft.irfft(M * np.conj(K), n, axis=1) + (b - m)
    else:
        raise ValueError(kind)
    return f, b


def blunt(z, pixel_nm, radius_nm):
    """Surface z (nm) seen by a parabolic tip of this radius. The parabola is separable, so two 1-D passes are exact."""
    if radius_nm <= 0:
        return z
    h = max(1, int(np.ceil(np.sqrt(2 * radius_nm * np.ptp(z)) / pixel_nm)))
    p = -((np.arange(-h, h + 1) * pixel_nm) ** 2) / (2 * radius_nm)
    return grey_dilation(grey_dilation(z, structure=p[None]), structure=p[:, None])


def worn_tip(r, pixel_nm, radius_nm):
    """Noise comes after the tip: blunt the mean of the aligned passes, then give each pass its own noise back."""
    f, b = r["images"]
    m = (f + b) / 2
    t = blunt(m, pixel_nm, radius_nm)
    return t + (f - m), t + (b - m)


RADII = (0, 20, 50, 100, 200)


def tip_ladder(results, pixel_nm, names, radii=RADII):
    """Blunt real scans with tips of known radius. Columns are changes relative to the untouched scan."""
    rows = []
    for n in names:
        ref = score(*worn_tip(results[n], pixel_nm[n], 0))
        for R in radii:
            r = score(*worn_tip(results[n], pixel_nm[n], R))
            rows.append({"name": n, "radius_nm": R, "score": r["score"], "agreement": r["agreement"], **tip_check(r, ref)})
    return pd.DataFrame(rows)


def real_ladder(results, names, levels=(0, 0.25, 0.5, 1, 2)):
    rows = []
    for n in names:
        for kind in DAMAGE:
            for i, v in enumerate(levels):
                f, b = damage_real(results[n], kind, v, rng=i) if v else results[n]["images"]
                rows.append({"name": n, "defect": kind, "level": i, "score": score(f, b)["score"]})
    return pd.DataFrame(rows)


def always_falls(t):
    """(trials where the score falls at every step, trials where severe < none, number of trials)"""
    w = t.pivot_table(index=["name", "defect"], columns="level", values="score").to_numpy()
    return int((np.diff(w, axis=1) < 0).all(axis=1).sum()), int((w[:, -1] < w[:, 0]).sum()), len(w)


# ---------------------------------------------------------------- the score as a reward
def virtual_scan(z, speed, gain, rng=None):
    """Toy microscope. Fast scans add noise and lag; low gain smears; high gain rings."""
    s = z.std()
    noise = s * (0.05 * np.sqrt(speed) + 0.03 * gain ** 2)
    ring = s * max(0.0, gain - 2.5) * 0.8
    return scan(z, noise=noise, slow_feedback=1.5 * speed / gain, interference=ring,
                line_jumps=s * 0.4 / speed, lag_px=0, rng=rng)


GRID = np.array([(s, g) for s in np.geomspace(0.3, 20, 14) for g in np.geomspace(0.3, 5, 14)])


@lru_cache(maxsize=64)
def _sample(seed, n):
    """Surface of one sample and the true fidelity of every setting of the grid."""
    z = surface(n, rng=seed + 50)
    return z, np.array([fidelity(virtual_scan(z, *p, rng=7)[0], z) for p in GRID])


def tune(budget=15, seed=0, n=192, start=2):
    """Bayesian optimisation of speed and gain, with only the score as reward and `start` random first scans."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel

    rng = np.random.default_rng(seed)
    (z, truth), logg = _sample(seed, n), np.log(GRID)
    reward = lambda i: score(*virtual_scan(z, *GRID[i], rng=rng))["score"]
    tried = list(rng.choice(len(GRID), start, replace=False))
    got = [reward(i) for i in tried]
    while len(tried) < budget:
        gp = GaussianProcessRegressor(RBF([1.0, 1.0], (0.2, 10)) + WhiteKernel(0.01, (1e-4, 1)), normalize_y=True).fit(logg[tried], got)
        mu, sd = gp.predict(logg, return_std=True)
        ucb = mu + 1.5 * sd; ucb[tried] = -np.inf
        i = int(np.argmax(ucb)); tried.append(i); got.append(reward(i))
    best = tried[int(np.argmax(got))]
    return {"seed": seed, "budget": budget, "fidelity_chosen": truth[best], "fidelity_best_possible": truth.max(),
            "fidelity_average_setting": truth.mean()}


@lru_cache(maxsize=64)
def reward_ceiling(seed, n=192):
    """Try every setting of the grid and keep the one with the highest score: the most any optimiser can get."""
    rng, (z, truth) = np.random.default_rng(1000 + seed), _sample(seed, n)
    got = np.array([score(*virtual_scan(z, *p, rng=rng))["score"] for p in GRID])
    return {"seed": seed, "ceiling": truth[got.argmax()], "rank_correlation": spearmanr(got, truth).statistic}
