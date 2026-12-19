"""Three measurements on the per-position SEPARATION along the expert lines (TRAIN only):
the three means, a bimodality test, and whether the two dark lines differ.
Criteria, written before the first run: results/means_modes/criteria_means_modes.json.
No training; the ruler (app/core.py) is used unchanged.

  python means_and_modes_v1.py --smoke     TEM 17, 2 random draws, 50 replicates -> .../smoke/
  python means_and_modes_v1.py             full pass
  python means_and_modes_v1.py --diptest   check the dip statistic against an exact solution
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

import nm_check_v1 as S
from nm_check_v1 import COL, GROUP, TRAIN, core, log, med, sep

OUT = S.ROOT / "results" / "means_modes"
SEED, STEP = 0, 0.025                      # um between positions
N_DRAWS, B_NULL, B_PIECE = 20, 1000, 10000
G15_NM, G16_N, WIN_UM = 15.0, 50, 0.5
GROUPS = {"3.38 nm": ("17", "26"), "5.51 nm": ("11", "28", "38")}


# ------------------------------------------------------------------ Hartigan's dip
def dip(x):
    """Hartigan & Hartigan 1985, algorithm AS 217 (structure of R diptest's dip.c).
    Checked against an exact linear programme with --diptest."""
    x = np.r_[np.nan, np.sort(np.asarray(x, float))].tolist()          # 1-indexed
    n = len(x) - 1
    if n < 2 or x[1] == x[n]:
        return 0.5 / n
    mn, mj = [0] * (n + 1), [0] * (n + 1)
    mn[1] = 1
    for j in range(2, n + 1):                                          # convex minorant links
        mn[j] = j - 1
        while True:
            a, b = mn[j], mn[mn[j]]
            if a == 1 or (x[j] - x[a]) * (a - b) < (x[a] - x[b]) * (j - a):
                break
            mn[j] = b
    mj[n] = n
    for k in range(n - 1, 0, -1):                                      # concave majorant links
        mj[k] = k + 1
        while True:
            a, b = mj[k], mj[mj[k]]
            if a == n or (x[k] - x[a]) * (a - b) < (x[a] - x[b]) * (k - a):
                break
            mj[k] = b
    low, high, best = 1, n, 1.0                                        # best in units of 1/(2n)
    while True:
        gcm, lcm = [0, high], [0, low]
        while gcm[-1] > low:
            gcm.append(mn[gcm[-1]])
        while lcm[-1] < high:
            lcm.append(mj[lcm[-1]])
        ng, nl = len(gcm) - 1, len(lcm) - 1
        ig, ih, ix, iv = ng, nl, ng - 1, 2
        d = 0.0
        if ng != 2 or nl != 2:
            while True:
                gx, lv = gcm[ix], lcm[iv]
                if gx > lv:
                    g1 = gcm[ix + 1]
                    dx = (lv - g1 + 1) - (x[lv] - x[g1]) * (gx - g1) / (x[gx] - x[g1])
                    iv += 1
                    if dx >= d:
                        d, ig, ih = dx, ix + 1, iv - 1
                else:
                    l1 = lcm[iv - 1]
                    dx = (x[gx] - x[l1]) * (lv - l1) / (x[lv] - x[l1]) - (gx - l1 - 1)
                    ix -= 1
                    if dx >= d:
                        d, ig, ih = dx, ix + 1, iv
                ix, iv = max(ix, 1), min(iv, nl)
                if gcm[ix] == lcm[iv]:
                    break
        else:
            d = 1.0
        if d < best:
            break
        for seq, start, convex in ((gcm, ig, True), (lcm, ih, False)):
            for j in range(start, len(seq) - 1):
                a, b = (seq[j + 1], seq[j]) if convex else (seq[j], seq[j + 1])
                top = 1.0
                if b - a > 1 and x[b] != x[a]:
                    c = (b - a) / (x[b] - x[a])
                    for jj in range(a, b + 1):
                        t = (jj - a + 1) - (x[jj] - x[a]) * c if convex else (x[jj] - x[a]) * c - (jj - a - 1)
                        top = max(top, t)
                best = max(best, top)
        if low == gcm[ig] and high == lcm[ih]:
            break
        low, high = gcm[ig], lcm[ih]
    return best / (2 * n)


def dip_exact(x):
    """Linear programme over every mode position (slow; only to check dip())."""
    x = np.sort(np.asarray(x, float))
    n, best = len(x), 1.0
    for k in range(n):
        # variables: F at every point (left limit at the mode), F at the mode from the right, d
        nv = n + 2
        idx_r = list(range(n))
        idx_r[k] = n
        A, b = [], []

        def add(coef, rhs):
            row = np.zeros(nv)
            for i, c in coef:
                row[i] += c
            A.append(row); b.append(rhs)

        for i in range(n):
            lo_i, up_i = (i + 1) / n, i / n
            for var, low, high in ([(i, lo_i, up_i)] if i != k else [(k, k / n, k / n), (n, lo_i, lo_i)]):
                add([(var, 1), (-1, -1)], high)
                add([(var, -1), (-1, -1)], -low)
        add([(k, 1), (n, -1)], 0)
        left = list(range(k + 1))
        right = idx_r[k:]

        def slope(seq, pos, j):
            w = 1.0 / (x[pos[j + 1]] - x[pos[j]])
            return [(seq[j + 1], w), (seq[j], -w)]

        lpos, rpos = list(range(k + 1)), list(range(k, n))
        for j in range(len(left) - 2):
            add(slope(left, lpos, j) + [(v, -c) for v, c in slope(left, lpos, j + 1)], 0)
        if len(left) > 1:
            add([(v, -c) for v, c in slope(left, lpos, 0)], 0)
        for j in range(len(right) - 2):
            add(slope(right, rpos, j + 1) + [(v, -c) for v, c in slope(right, rpos, j)], 0)
        if len(right) > 1:
            add([(v, -c) for v, c in slope(right, rpos, len(right) - 2)], 0)
        obj = np.zeros(nv); obj[-1] = 1
        r = linprog(obj, A_ub=np.array(A), b_ub=b, bounds=[(0, 1)] * (nv - 1) + [(0, None)], method="highs")
        if r.success:
            best = min(best, r.fun)
    return best


def check_dip(n_cases=200):
    rng = np.random.default_rng(SEED)
    diff = []
    for t in range(n_cases):
        n = int(rng.integers(5, 40))
        x = rng.normal(0, 1, n) + (t % 2) * 4 * rng.integers(0, 2, n)
        diff.append(dip(x) - dip_exact(x))
    d = np.abs(diff)
    log(f"dip check on {n_cases} samples: max |difference| {d.max():.2e}, mean {d.mean():.2e}")
    return float(d.max())


# ------------------------------------------------------------------ per-position data
def positions(n, lines):
    """core.measure_lines on polylines -> one row per position, with depth/noise and FWHM per side."""
    img, _, px = S.image(n)
    r = core.measure_lines(img, px, lines)
    used = r["used"]
    sig = np.array([sep.point_noise(img, int(y), int(x), px) if u else np.nan
                    for (x, y), u in zip(r["xy"], used)])
    f = r["fit"]                                             # left = bright side of the piece
    return pd.DataFrame(dict(
        piece=r["line"], pos_um=r["pos_um"], used=used, sep=r["sep_nm"], reason=r["reason"],
        depth_bright=f["depth_left"] / sig, depth_dark=f["depth_right"] / sig,
        fwhm_bright=f["fwhm_left"], fwhm_dark=f["fwhm_right"]))


def random_draw(args):
    n, k, templates = args
    rng = np.random.default_rng([SEED, int(n), 100, k])
    return k, positions(n, S.random_lines(n, templates, rng))


def three_means(x):
    x = np.asarray(x, float)
    return dict(median=med(x), arithmetic=float(x.mean()), harmonic=float(len(x) / (1 / x).sum()))


def corr_length(d):
    """First lag (um) with autocorrelation < 1/e, pairs within a piece; and the curve."""
    a = d[d.used]
    m, v = a.sep.mean(), a.sep.var(ddof=0)
    grids = [np.where(p.used, p.sep - m, np.nan) for _, p in d.groupby("piece")]
    curve = [1.0]
    for k in range(1, 400):
        prod = np.concatenate([g[k:] * g[:-k] for g in grids if len(g) > k] or [np.array([])])
        prod = prod[np.isfinite(prod)]
        if not len(prod):
            break
        curve.append(float(prod.mean() / v))
        if curve[-1] < 1 / np.e:
            return k * STEP, curve
    return np.nan, curve


def neighbour_median(d):
    out = []
    for _, p in d.groupby("piece"):
        u = np.flatnonzero(p.used.to_numpy())
        v = p.sep.to_numpy()
        for i in np.flatnonzero(~p.used.to_numpy()):
            before, after = u[u < i], u[u > i]
            out += ([v[before[-1]]] if len(before) else []) + ([v[after[0]]] if len(after) else [])
    return med(out)


# ------------------------------------------------------------------ bimodality
def thinned(pieces, step):
    """pieces: list of value arrays (nan = rejected) with their thinning step in positions."""
    v = np.concatenate([p[::s] for p, s in zip(pieces, step)])
    return v[np.isfinite(v)]


def delta_bic(x):
    x = x[:, None]
    b = [GaussianMixture(k, n_init=3, reg_covar=25.0, random_state=SEED).fit(x).bic(x) for k in (1, 2)]
    return float(b[0] - b[1])


def null_values(args):
    """One block-bootstrap replicate of the unimodal null."""
    blocks, steps, sizes, seed = args
    rng = np.random.default_rng([SEED, 7, seed])
    out = []
    for bl, s, size in zip(blocks, steps, sizes):            # one image
        seq, n = [], 0
        while n < size:
            seq.append(bl[rng.integers(len(bl))])
            n += len(seq[-1])
        v = np.concatenate(seq)[:size][::s]
        out.append(v[np.isfinite(v)])
    x = np.concatenate(out)
    return (dip(x), delta_bic(x)) if len(x) > 3 else (np.nan, np.nan)


def bimodality(pieces_by_image, steps_by_image, pool, b):
    """pieces_by_image: per image a list of arrays; steps: positions per correlation length."""
    obs = np.concatenate([thinned(p, [s] * len(p)) for p, s in zip(pieces_by_image, steps_by_image)])
    all_v = np.concatenate([np.concatenate(p) for p in pieces_by_image])
    ok = np.isfinite(all_v)
    logv = np.log(all_v[ok])
    rank = np.argsort(np.argsort(all_v[ok]))
    mapped = np.full(len(all_v), np.nan)
    mapped[ok] = np.exp(norm.ppf((rank + 1) / (ok.sum() + 1), logv.mean(), logv.std()))
    blocks, sizes, i = [], [], 0
    for pieces, s in zip(pieces_by_image, steps_by_image):
        bl, size = [], 0
        for p in pieces:
            m = mapped[i:i + len(p)]
            i += len(p); size += len(p)
            bl += [m[a:a + s] for a in range(0, len(m), s)]
        blocks.append(bl); sizes.append(size)
    null = np.array(pool.map(null_values, [(blocks, steps_by_image, sizes, k) for k in range(b)], chunksize=10))
    d, db = dip(obs), delta_bic(obs)
    p_dip = float(np.mean(null[:, 0] >= d))
    p_bic = float(np.mean(null[:, 1] >= db))
    gm = GaussianMixture(2, n_init=3, reg_covar=25.0, random_state=SEED).fit(obs[:, None])
    order = np.argsort(gm.means_[:, 0])
    return dict(n_thinned=len(obs), dip=d, p_dip=p_dip, delta_bic=db, delta_bic_null95=float(np.percentile(null[:, 1], 95)),
                p_bic=p_bic, bimodal=bool(p_dip < 0.05 and p_bic < 0.05),
                gmm_means=[round(float(v), 1) for v in gm.means_[order, 0]],
                gmm_weights=[round(float(v), 2) for v in gm.weights_[order]])


def running_median(d):
    half = int(round(WIN_UM / 2 / STEP))
    out = np.full(len(d), np.nan)
    start = 0
    for _, p in d.groupby("piece", sort=False):
        v = np.where(p.used, p.sep, np.nan)
        for i in range(len(v)):
            w = v[max(i - half, 0):i + half + 1]
            w = w[np.isfinite(w)]
            if len(w) >= 5:
                out[start + i] = np.median(w)
        start += len(v)
    return out


# ------------------------------------------------------------------ asymmetry
def piece_bootstrap(a, col, rng, b):
    groups = [g[col].to_numpy() for _, g in a.groupby("piece")]
    vals = [np.median(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
            for _ in range(b)]
    return np.percentile(vals, [2.5, 97.5])


def sides(d):
    a = d[d.used].copy()
    a["d_depth"] = a.depth_bright - a.depth_dark
    a["d_fwhm"] = a.fwhm_bright - a.fwhm_dark
    return a


def asymmetry(n, d, rng, b):
    a = sides(d)
    rows = []

    def row(g, piece):
        return dict(image=f"TEM {n}", piece=piece, n_profiles=len(g),
                    **{f"{k}_{s}": med(g[f"{k}_{s}"]) for k in ("depth", "fwhm") for s in ("bright", "dark")},
                    depth_diff=med(g.d_depth), fwhm_diff_nm=med(g.d_fwhm))

    rows += [row(g, int(p) + 1) for p, g in a.groupby("piece")]
    whole = row(a, "ALL")
    for col, key in (("d_depth", "depth"), ("d_fwhm", "fwhm")):
        lo, hi = piece_bootstrap(a, col, rng, b)
        whole.update({f"{key}_ci_lo": lo, f"{key}_ci_hi": hi, f"{key}_differs": bool(lo > 0 or hi < 0)})
    return rows + [whole], whole


# ------------------------------------------------------------------ figure 27
def figure(data, table, path):
    images = [n for n in TRAIN if n in data]
    groups = [g for g in GROUPS if any(n in data for n in GROUPS[g])]
    fig = plt.figure(figsize=(14, 2.2 * len(images) + 4), facecolor=COL["bg"])
    gs = fig.add_gridspec(len(images) + 1, 2, height_ratios=[1] * len(images) + [2], hspace=0.62, wspace=0.15)
    ymax = 310
    for i, n in enumerate(images):
        d = data[n]
        ax = fig.add_subplot(gs[i, :])
        ax.plot(d.pos_um[d.used], d.sep[d.used], ".", ms=2.2, color=COL["B"], alpha=0.35,
                label="one position every 25 nm")
        smooth = running_median(d)
        for _, idx in d.groupby("piece").indices.items():
            ax.plot(d.pos_um.to_numpy()[idx], smooth[idx], color=COL["ink"], lw=1.4)
        ax.plot([], [], color=COL["ink"], lw=1.4, label="running median over 500 nm (breaks at piece ends)")
        r = table.loc[f"TEM {n}"]
        ax.set_title(f"TEM {n} ({GROUP[n]}/px): median {r['median']:.0f} nm, correlation length "
                     f"{r.correlation_length_um:.3f} µm", loc="left", fontsize=10)
        ax.set_ylim(0, ymax)
        ax.set_xlim(0, d.pos_um.max() + STEP)
        ax.set_ylabel("nm")
        S.style(ax)
        if i == 0:
            ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    ax.set_xlabel("position along the expert's line (µm, pieces joined end to end)")
    for k, g in enumerate(groups):
        ax = fig.add_subplot(gs[len(images), k])
        ns = [n for n in GROUPS[g] if n in data]
        v = np.concatenate([data[n].sep[data[n].used] for n in ns])
        ax.hist(v, bins=np.arange(20, 305, 10), color=COL["B"], alpha=0.55, edgecolor=COL["bg"])
        m = three_means(v)
        warn = [n for n in ns if not table.loc[f"TEM {n}", "G15_pass"]]
        for (name, value), style, colour in zip(m.items(), ("-", "--", ":"), (COL["ink"], "#eb6834", "#008300")):
            text = f"{name} {'mean ' if name != 'median' else ''}{value:.0f} nm"
            if name == "harmonic" and warn:
                text += f"\nWARNING: rejection is thickness-biased\n(TEM {', '.join(warn)})"
            if name == "harmonic" and (v < 20).any():
                text += f"\n{int((v < 20).sum())} reading below 20 nm lowers it to this\n(without it {three_means(v[v >= 20])['harmonic']:.0f} nm)"
            ax.axvline(value, ls=style, color=colour, lw=2, label=text)
        ax.set_title(f"{g}/px group: {len(v)} accepted positions", loc="left", fontsize=10)
        ax.set_xlabel("SEPARATION between the two dark lines (nm)")
        ax.set_ylabel("positions")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.75)                  # room for the legend above the bars
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        S.style(ax)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=COL["bg"])
    plt.close(fig)


# ------------------------------------------------------------------ run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--diptest", action="store_true")
    args = ap.parse_args()
    if args.diptest:
        assert check_dip() < 1e-5
        return
    crit = json.loads((OUT / "criteria_means_modes.json").read_text())
    assert crit["written_before_running"]
    out = OUT / "smoke" if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    images = ("17",) if args.smoke else TRAIN
    n_draws, b_null, b_piece = (2, 50, 200) if args.smoke else (N_DRAWS, B_NULL, B_PIECE)
    t0 = time.time()
    log("start means_and_modes_v1", "args", sys.argv[1:], "seed", SEED, "output", out)
    rng = np.random.default_rng(SEED)
    data, rows, asym, rand, curves, results = {}, [], [], [], {}, {}
    with Pool(S.WORKERS) as pool:
        for n in images:
            px = S.image(n)[2]
            lines = S.expert_lines(n)
            d = data[n] = positions(n, lines)
            cache = S.ROOT / "results" / "nm_check" / "cache" / f"lines_{n}.npz"
            z = np.load(cache)
            assert len(d) == len(z["A_sep"]) and np.allclose(d.sep, z["A_sep"], equal_nan=True), f"TEM {n} differs"
            x = d.sep[d.used].to_numpy()
            m = three_means(x)
            beside = neighbour_median(d)
            cl, curves[n] = corr_length(d)
            n_ind = min(len(d) * STEP / cl, d.used.sum())
            reasons = pd.Series([k for r in d.reason[~d.used] for k in
                                 {p.replace("_left", "").replace("_right", "") for p in r.split("+")}]).value_counts()
            a_rows, whole = asymmetry(n, d, rng, b_piece)
            asym += a_rows
            templates = S.hand_like(lines, px)
            for k, r in pool.map(random_draw, [(n, k, templates) for k in range(n_draws)]):
                s = sides(r)
                rand.append(dict(image=f"TEM {n}", draw=k, n_used=len(s), rej_pct=100 * (1 - r.used.mean()),
                                 **three_means(r.sep[r.used]), correlation_length_um=corr_length(r)[0],
                                 depth_diff=med(s.d_depth), fwhm_diff_nm=med(s.d_fwhm)))
            rr = pd.DataFrame([q for q in rand if q["image"] == f"TEM {n}"])
            for key, real in (("depth", whole["depth_diff"]), ("fwhm", whole["fwhm_diff_nm"])):
                col = "depth_diff" if key == "depth" else "fwhm_diff_nm"
                lo, hi = np.percentile(rr[col], [2.5, 97.5])
                whole.update({f"random_{key}_diff_median": rr[col].median(), f"random_{key}_lo": lo,
                              f"random_{key}_hi": hi, f"{key}_outside_random": bool(real < lo or real > hi)})
            rows.append(dict(
                image=f"TEM {n}", px_nm=round(px, 4), group=GROUP[n], **m, n_used=int(d.used.sum()),
                n_rejected=int((~d.used).sum()), rej_pct=100 * (1 - d.used.mean()),
                p5=float(np.percentile(x, 5)), p95=float(np.percentile(x, 95)),
                median_beside_rejected=beside, beside_minus_median=beside - m["median"],
                G15_pass=bool(abs(beside - m["median"]) < G15_NM),
                **{f"reject_{k}_pct": 100 * v / (~d.used).sum() for k, v in reasons.items()},
                correlation_length_um=cl, r_at_lag1=curves[n][1], traced_um=len(d) * STEP,
                independent_positions=float(n_ind),
                **{f"random_{k}": float(rr[k].median()) for k in
                   ("median", "arithmetic", "harmonic", "rej_pct", "correlation_length_um")}))
            log(f"TEM {n}: median {m['median']:.1f} arith {m['arithmetic']:.1f} harm {m['harmonic']:.1f} "
                f"(random {rows[-1]['random_median']:.1f}/{rows[-1]['random_arithmetic']:.1f}/"
                f"{rows[-1]['random_harmonic']:.1f}); beside rejected {beside:.1f} G15 {rows[-1]['G15_pass']}; "
                f"corr length {cl:.3f} um (random {rows[-1]['random_correlation_length_um']:.3f}), "
                f"independent {n_ind:.0f}")
            log(f"  sides bright-dark: depth {whole['depth_diff']:+.2f} [{whole['depth_ci_lo']:+.2f}, "
                f"{whole['depth_ci_hi']:+.2f}] random {whole['random_depth_lo']:+.2f}..{whole['random_depth_hi']:+.2f}; "
                f"FWHM {whole['fwhm_diff_nm']:+.2f} [{whole['fwhm_ci_lo']:+.2f}, {whole['fwhm_ci_hi']:+.2f}] "
                f"random {whole['random_fwhm_lo']:+.2f}..{whole['random_fwhm_hi']:+.2f}")

        T = pd.DataFrame(rows).set_index("image")
        for g, names in GROUPS.items():
            names = [n for n in names if n in data]
            if not names:
                continue
            steps = {n: max(int(round(T.loc[f"TEM {n}", "correlation_length_um"] / STEP)), 1) for n in names}
            vals = {n: [np.where(p.used, p.sep, np.nan) for _, p in data[n].groupby("piece")] for n in names}
            count = float(sum(T.loc[f"TEM {n}", "independent_positions"] for n in names))
            res = results[g] = dict(independent_positions=count, testable=bool(count >= G16_N))
            if count >= G16_N:
                res["group_test"] = bimodality([vals[n] for n in names], [steps[n] for n in names], pool, b_null)
                res["per_image"] = {
                    f"TEM {n}": bimodality([vals[n]], [steps[n]], pool, b_null)
                    for n in names if T.loc[f"TEM {n}", "independent_positions"] >= G16_N}
            # spatial version: one running-median value per window length
            w = int(round(WIN_UM / STEP))
            sm = []
            for n in names:
                smooth = running_median(data[n])
                idx = data[n].groupby("piece").indices
                sm.append([smooth[i] for _, i in sorted(idx.items())])
            n_win = int(sum(len(thinned(p, [w] * len(p))) for p in sm))
            res["spatial"] = dict(windows=n_win, testable=bool(n_win >= G16_N))
            if n_win >= G16_N:
                one_per_window = [[p[::w] for p in image] for image in sm]
                res["spatial"]["test"] = bimodality(one_per_window, [1] * len(names), pool, b_null)
            log(g, json.dumps(res))

    differs = [r for r in asym if r["piece"] == "ALL" and (r["depth_differs"] or r["fwhm_differs"])]
    signs = {k: sorted({int(np.sign(r[f"{c}"])) for r in asym if r["piece"] == "ALL" and r[f"{k}_differs"]})
             for k, c in (("depth", "depth_diff"), ("fwhm", "fwhm_diff_nm"))}
    results["G17"] = dict(images_differing=len(differs), passed=bool(len(differs) >= 3),
                          which=[r["image"] for r in differs], signs_among_differing=signs)
    results["G15"] = {i: bool(v) for i, v in T.G15_pass.items()}
    T["harmonic_warning"] = ["" if ok else "rejection is thickness-biased (G15 failed)" for ok in T.G15_pass]
    T.reset_index().to_csv(out / "means_by_image.csv", index=False, float_format="%.4f")
    pd.DataFrame(asym).to_csv(out / "asymmetry_by_piece.csv", index=False, float_format="%.4f")
    pd.DataFrame(rand).to_csv(out / "random_control.csv", index=False, float_format="%.4f")
    ac = pd.DataFrame([dict(image=f"TEM {n}", lag_um=k * STEP, r=v) for n in curves
                       for k, v in enumerate(curves[n])])
    ac.to_csv(out / "autocorrelation.csv", index=False, float_format="%.4f")
    (out / "results_means_modes.json").write_text(json.dumps(results, indent=1))
    figure(data, T, out / "figure27_means_modes.png")
    log("G17", results["G17"])
    log(f"end means_and_modes_v1, {time.time() - t0:.0f} s; files in {out}: means_by_image.csv, "
        "asymmetry_by_piece.csv, random_control.csv, autocorrelation.csv, results_means_modes.json, "
        "figure27_means_modes.png")


if __name__ == "__main__":
    main()
