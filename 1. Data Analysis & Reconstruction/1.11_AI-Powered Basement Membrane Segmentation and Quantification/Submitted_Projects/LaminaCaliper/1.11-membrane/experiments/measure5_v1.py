"""Five measurements on the ruler and the membrane lines (TRAIN only; nothing trained).
  1 sub-pixel readings   2 rejection bias   3 orthogonal intercepts   4 curvature
  5 long-range correlation on the operator's own tracings
Criteria, written before the first run: results/measure5/criteria_measure5.json.
separation.py, app/core.py and metric_v2.py are used unchanged.

  python measure5_v1.py --smoke     TEM 17 only, 3 random draws, 2 grids -> results/measure5/smoke/
  python measure5_v1.py             full pass
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

import nm_check_v1 as S
import means_and_modes_v1 as M
from nm_check_v1 import COL, GROUP, TRAIN, core, log, med, sep
from profile_check import HALF_LEN_NM, STEP_PX
from profile_check import measure as background
import verify_core as vc

ROOT = S.ROOT
OUT = ROOT / "results" / "measure5"
SEED, STEP = 0, 0.025                         # um between positions
N_DRAWS, N_DRAWS_OP = 100, 200
GRID_NM, N_GRIDS, SMOOTH_NM = 250.0, 20, 300.0
CURV_HALF_NM = 100.0
LAGS_R = range(8, 21)                         # 200-500 nm
GROUPS = M.GROUPS
OP = ROOT / "results" / "operator_study"


# ------------------------------------------------------------------ per-position data
def curvature(lines, px, piece, xy):
    """Unsigned curvature (1/um) of the line at each position: quadratic fit over +-100 nm."""
    half = max(int(round(CURV_HALF_NM / px)), 3)
    dense = [vc.resample(p, 1.0) for p in lines]
    trees = [cKDTree(p) for p in dense]
    out = np.full(len(piece), np.nan)
    for i, (li, q) in enumerate(zip(piece, xy)):
        j = trees[li].query(q)[1]
        if j - half < 0 or j + half >= len(dense[li]):
            continue
        w = dense[li][j - half:j + half + 1]
        c = w.mean(0)
        _, _, vt = np.linalg.svd(w - c, full_matrices=False)
        u, v = (w - c) @ vt[0], (w - c) @ vt[1]
        a, b, _ = np.polyfit(u, v, 2)
        u0 = (q - c) @ vt[0]
        out[i] = abs(2 * a) / (1 + (2 * a * u0 + b) ** 2) ** 1.5 / px * 1000
    return out


def positions(n, lines, curv=False):
    """core.measure_lines on polylines -> one row per position."""
    img, _, px = S.image(n)
    r = core.measure_lines(img, px, lines)
    d = pd.DataFrame(dict(
        piece=r["line"], pos_um=r["pos_um"], used=r["used"], sep=r["sep_nm"], reason=r["reason"],
        x=r["xy"][:, 0], y=r["xy"][:, 1], t_left=r["t_left_nm"], t_right=r["t_right_nm"],
        ax=r["axis_xy"][:, 0], ay=r["axis_xy"][:, 1], nx=r["normal_xy"][:, 0], ny=r["normal_xy"][:, 1]))
    if curv:
        d["curv"] = curvature(lines, px, d.piece.to_numpy(), d[["x", "y"]].to_numpy(float))
    return d


def random_job(args):
    """One random placement of the given shapes, measured."""
    n, tag, k, templates = args
    rng = np.random.default_rng([SEED, int(n), tag, k])
    d = positions(n, S.random_lines(n, templates, rng), curv=(tag == 0))
    return k, d[["piece", "pos_um", "used", "sep"] + (["curv"] if tag == 0 else [])]


def grids(d, value="sep"):
    """Per piece: values on the 25 nm grid (nan where rejected or missing)."""
    out = []
    for _, p in d.groupby("piece", sort=True):
        i = np.rint((p.pos_um.to_numpy() - p.pos_um.iloc[0]) / STEP).astype(int)
        g = np.full(i.max() + 1, np.nan)
        g[i] = np.where(p.used, p[value], np.nan)
        out.append(g)
    return out


def acf(d, lags):
    v = d.sep[d.used]
    m, var = v.mean(), v.var(ddof=0)
    gs = [g - m for g in grids(d)]
    out = []
    for k in lags:
        prod = np.concatenate([g[k:] * g[:-k] for g in gs if len(g) > k] or [np.array([np.nan])])
        prod = prod[np.isfinite(prod)]
        out.append(float(prod.mean() / var) if len(prod) >= 10 else np.nan)
    return np.array(out)


def long_r(d):
    return float(np.nanmean(acf(d, LAGS_R)))


def operator_tracings(n):
    out = []
    for f in sorted(OP.glob(f"op_{n}_*.csv")):
        d = pd.read_csv(f, comment="#")
        d = d.rename(columns={"line": "piece", "x_px": "x", "y_px": "y", "sep_nm": "sep"})
        d["used"] = d.used == 1
        out.append((f.stem, d))
    return out


def running(d, half_um=0.25, min_n=5):
    """Running median of accepted values at every position (same piece)."""
    out = np.full(len(d), np.nan)
    pos, v = d.pos_um.to_numpy(), np.where(d.used, d.sep, np.nan)
    for idx in d.groupby("piece").indices.values():
        for i in idx:
            w = v[idx][np.abs(pos[idx] - pos[i]) <= half_um + 1e-9]
            w = w[np.isfinite(w)]
            if len(w) >= min_n:
                out[i] = np.median(w)
    return out


# ------------------------------------------------------------------ part 1
def summarise(x):
    return M.three_means(x) if len(x) else dict(median=np.nan, arithmetic=np.nan, harmonic=np.nan)


def diagnose(n, lines, row):
    """Where did the two fits start and where did they end, for one accepted position."""
    img, _, px = S.image(n)
    path = core.pixel_path(lines[int(row.piece)], 1.0)[0]
    j = int(np.argmin(np.hypot(path[:, 1] - row.x, path[:, 0] - row.y)))
    m = core.measure_points(img, px, path, [j])[0]
    y = m["raw"](sep.GRID)
    s = ndi.gaussian_filter1d(y, px)
    i_l = sep.nearest_deep_min_idx(s, -sep.SEARCH[1], -sep.SEARCH[0], m["sigma"])
    i_r = sep.nearest_deep_min_idx(s, sep.SEARCH[0], sep.SEARCH[1], m["sigma"])
    return dict(start_left_nm=float(sep.GRID[i_l]), start_right_nm=float(sep.GRID[i_r]),
                fit_left_nm=float(m["t_left"]), fit_right_nm=float(m["t_right"]),
                sep_again_nm=float(m["sep"]), sigma=float(m["sigma"])), (sep.GRID, y, s)


def part1(ctx):
    images, E = ctx["images"], ctx["expert"]
    pub = pd.read_csv(ROOT / "results" / "separation_ruleb.csv")
    pub = pub[pub.image.isin([f"TEM {n}" for n in TRAIN])]                  # TEST rows dropped unread
    census, listing = [], []
    profile = None
    for n in images:
        px = S.image(n)[2]
        sources = [("expert line", E[n]), ("published 200-point sample", None)]
        sources += [(name, d) for name, d in ctx["operator"].get(n, [])]
        for name, d in sources:
            if d is None:
                p = pub[pub.image == f"TEM {n}"]
                d = pd.DataFrame(dict(used=p.readable.astype(str) == "True", sep=p.sep, t_left=p.t_left,
                                      t_right=p.t_right, x=p.col, y=p.row, pos_um=p.arc_um, piece=p.segment))
            a = d[d.used]
            x = a.sep.to_numpy()
            row = dict(image=f"TEM {n}", px_nm=round(px, 4), source=name, n_accepted=len(x))
            for key, lim in (("1px", px), ("2px", 2 * px), ("20nm", 20.0)):
                row[f"n_below_{key}"] = int((x < lim).sum())
                row[f"pct_below_{key}"] = 100 * (x < lim).mean()
            variants = {"current": x, "A_no_below_2px": x[x >= 2 * px], "B_no_below_20nm": x[x >= 20]}
            if "t_left" in a:
                bad = (a.t_left > -sep.SEARCH[0]) | (a.t_right < sep.SEARCH[0])
                row["n_centre_crossed"] = int(bad.sum())
                variants["C_no_centre_crossed"] = x[~bad.to_numpy()]
            for v, values in variants.items():
                row.update({f"{v}_{k}": val for k, val in summarise(values).items()})
            census.append(row)
            for _, r in a[a.sep < 2 * px].iterrows():
                item = dict(image=f"TEM {n}", source=name, px_nm=round(px, 4), sep_nm=r.sep, sep_px=r.sep / px,
                            x_px=r.x, y_px=r.y, pos_um=r.pos_um, piece=r.piece)
                if name == "expert line":
                    info, prof = diagnose(n, ctx["lines"][n], r)
                    item.update(info)
                    if profile is None or r.sep < profile["sep"]:
                        profile = dict(image=n, sep=r.sep, grid=prof[0], raw=prof[1], smooth=prof[2], **info)
                listing.append(item)
        e = [c for c in census if c["image"] == f"TEM {n}" and c["source"] == "expert line"][0]
        log(f"P1 TEM {n}: expert accepted {e['n_accepted']}, below 1 px {e['n_below_1px']}, below 2 px "
            f"{e['n_below_2px']}, below 20 nm {e['n_below_20nm']}, centre crossed {e['n_centre_crossed']}; "
            f"harmonic {e['current_harmonic']:.1f} -> A {e['A_no_below_2px_harmonic']:.1f} "
            f"C {e['C_no_centre_crossed_harmonic']:.1f}; median {e['current_median']:.1f} -> "
            f"C {e['C_no_centre_crossed_median']:.1f}")
    pd.DataFrame(census).to_csv(ctx["out"] / "subpixel_census.csv", index=False, float_format="%.4f")
    pd.DataFrame(listing).to_csv(ctx["out"] / "subpixel_readings.csv", index=False, float_format="%.4f")
    log(f"P1: {len(listing)} readings below 2 px in all sources")
    ctx["fig"]["p1"] = dict(profile=profile, census=pd.DataFrame(census))


# ------------------------------------------------------------------ part 2
def impute(d, order="pos_um"):
    """Accepted values plus, for each rejected position, the median of the accepted neighbours."""
    values = []
    for _, p in d.groupby("piece"):
        p = p.sort_values(order)
        v, u = p.sep.to_numpy(), np.flatnonzero(p.used.to_numpy())
        for i in np.flatnonzero(~p.used.to_numpy()):
            near = [v[k] for k in (u[u < i][-1:].tolist() + u[u > i][:1].tolist())]
            if near:
                values.append(np.median(near))
    return np.r_[d.sep[d.used].to_numpy(), values], len(values)


def bias_row(name, d):
    x = d.sep[d.used].to_numpy()
    both, n_imp = impute(d)
    r = float(1 - d.used.mean())
    raw, new = M.three_means(x), M.three_means(both)
    return dict(table="means", set=name, n_positions=len(d), n_accepted=len(x), n_imputed=n_imp, rej_pct=100 * r,
                **{f"raw_{k}": v for k, v in raw.items()}, **{f"imputed_{k}": v for k, v in new.items()},
                median_shift_nm=new["median"] - raw["median"],
                bound_median_low=float(np.quantile(x, max((0.5 - r) / (1 - r), 0))),
                bound_median_high=float(np.quantile(x, min(0.5 / (1 - r), 1))))


def part2(ctx):
    images, E, R = ctx["images"], ctx["expert"], ctx["random"]
    pub = pd.read_csv(ROOT / "results" / "separation_ruleb.csv")
    pub = pub[pub.image.isin([f"TEM {n}" for n in TRAIN])]
    rows, rates, pubsets = [], [], {}
    for n in images:
        rows.append(dict(source="expert line", image=f"TEM {n}", **bias_row(f"TEM {n}", E[n])))
        p = pub[pub.image == f"TEM {n}"]
        d = pd.DataFrame(dict(used=p.readable.astype(str) == "True", sep=p.sep, pos_um=p.arc_um,
                              piece=p.segment + 1000 * int(n)))
        pubsets[n] = d
        rows.append(dict(source="published 200-point sample", image=f"TEM {n}", **bias_row(f"TEM {n}", d)))
        # rejection rate against local separation, quartiles per image
        d = E[n]
        local = running(d)
        ok = np.isfinite(local)
        q = np.quantile(local[ok], [0, .25, .5, .75, 1])
        band = np.clip(np.searchsorted(q, local[ok], side="right") - 1, 0, 3)
        rnd = np.zeros((2, 4))
        for r in R[n]:
            loc = running(r)
            o = np.isfinite(loc)
            qr = np.quantile(loc[o], [0, .25, .5, .75, 1])
            b = np.clip(np.searchsorted(qr, loc[o], side="right") - 1, 0, 3)
            rnd[0] += np.bincount(b, (~r.used.to_numpy()[o]).astype(float), minlength=4)
            rnd[1] += np.bincount(b, minlength=4)
        for k in range(4):
            sel = band == k
            rates.append(dict(source="expert line", image=f"TEM {n}", table="rate_by_thickness", band=k + 1,
                              local_from_nm=q[k], local_to_nm=q[k + 1], n_positions=int(sel.sum()),
                              rej_pct=100 * float((~d.used.to_numpy()[ok][sel]).mean()),
                              random_rej_pct=100 * float(rnd[0, k] / rnd[1, k])))
        e = rows[-2]
        log(f"P2 TEM {n}: median {e['raw_median']:.1f}, with imputed {e['imputed_median']:.1f} "
            f"(shift {e['median_shift_nm']:+.1f}), outer range {e['bound_median_low']:.0f}-{e['bound_median_high']:.0f}; "
            f"rejection by local quartile " + " ".join(f"{x['rej_pct']:.0f}%" for x in rates[-4:])
            + " (random " + " ".join(f"{x['random_rej_pct']:.0f}%" for x in rates[-4:]) + ")")
    for g, names in GROUPS.items():
        names = [n for n in names if n in E]
        if not names:
            continue
        for source, sets in (("expert line", {n: E[n] for n in names}),
                             ("published 200-point sample", {n: pubsets[n] for n in names})):
            d = pd.concat([s.assign(piece=s.piece + 100000 * int(n)) for n, s in sets.items()])
            row = bias_row(f"{g} group (TRAIN)", d)
            rows.append(dict(source=source, image=f"{g} group (TRAIN)", **row))
            log(f"P2 {g} {source}: median {row['raw_median']:.1f} -> {row['imputed_median']:.1f}")
    pd.DataFrame(rows + rates).to_csv(ctx["out"] / "rejection_bias.csv", index=False, float_format="%.4f")
    per_image = {r["image"]: r["median_shift_nm"] for r in rows
                 if r["source"] == "expert line" and not r["image"].endswith("(TRAIN)")}
    ctx["results"]["G18"] = dict(material=bool(max(abs(v) for v in per_image.values()) > 7),
                                 median_shift_nm=per_image)
    log("P2 G18", ctx["results"]["G18"])
    ctx["fig"]["p2"] = dict(rows=pd.DataFrame(rows), rates=pd.DataFrame(rates))


# ------------------------------------------------------------------ part 3
def along(img, px, c, direction):
    """The ruler at centre c = (x, y) along a given unit direction (x, y): core's own sampling."""
    r = HALF_LEN_NM / px
    t_px = np.arange(-r, r + 1e-9, STEP_PX)
    t_nm = t_px * px
    prof = ndi.map_coordinates(img, np.vstack([c[1] + t_px * direction[1], c[0] + t_px * direction[0]]),
                               order=1, mode="nearest")
    bg = background(prof, t_nm)
    sgn = -1.0 if bg["bg_right"] > bg["bg_left"] else 1.0
    raw = lambda x: np.interp(sgn * np.asarray(x), t_nm, prof)
    sigma = sep.point_noise(img, int(round(c[1])), int(round(c[0])), px)
    return sep.measure(raw, px, sigma, rule="b")


def boundaries(d, lines, px):
    """The two dark lines as curves: fitted centres along the expert line, offsets smoothed by a
    300 nm running median. Returns (curve, width_nm toward the other curve, unit vector to it)."""
    out = []
    for li, piece in d.groupby("piece"):
        a = piece[piece.used]
        if len(a) < 3:
            continue
        dense = vc.resample(lines[li], 1.0)
        s = core.arc_length(dense)
        n = vc.shift(dense, 1.0) - dense                                    # consistent normals
        j = cKDTree(dense).query(a[["x", "y"]].to_numpy(float))[1]
        sign = np.sign(np.sum(a[["ax", "ay"]].to_numpy() * n[j])) or 1.0
        n = n * sign                                                         # + = core's "right"
        order = np.argsort(s[j])
        sj = s[j][order]
        off = {k: a[k].to_numpy()[order] for k in ("t_left", "t_right")}
        half = SMOOTH_NM / 2 / px
        smooth = {k: np.array([np.median(v[np.abs(sj - u) <= half]) for u in sj]) for k, v in off.items()}
        covered = np.min(np.abs(s[:, None] - sj[None, :]), axis=1) <= half
        o = {k: np.interp(s, sj, v) for k, v in smooth.items()}
        width = o["t_right"] - o["t_left"]
        for k, toward in (("t_left", 1.0), ("t_right", -1.0)):
            curve = dense + (o[k] / px)[:, None] * n
            out.append((curve, width, toward * n, covered))
    return out


def crossings(curve, covered, d_px, angle, offset):
    """Index positions (fractional) where the curve crosses the lines of a square test grid."""
    c, s = np.cos(angle), np.sin(angle)
    hits = []
    for u, o in ((curve @ np.array([c, s]), offset[0]), (curve @ np.array([-s, c]), offset[1])):
        cell = np.floor((u - o) / d_px)
        for i in np.flatnonzero(np.diff(cell) != 0):
            if covered[i] and covered[i + 1]:
                line = max(cell[i], cell[i + 1]) * d_px + o
                hits.append(i + (line - u[i]) / (u[i + 1] - u[i]))
    return hits


def intercept_job(args):
    n, g, bounds = args
    img, _, px = S.image(n)
    rng = np.random.default_rng([SEED, int(n), 3, g])
    angle = rng.uniform(0, np.pi / 2)
    offset = rng.uniform(0, GRID_NM / px, 2)
    half = max(int(round(100 / px)), 3)                       # tangent of the boundary over +-100 nm
    out = []
    H, W = img.shape
    for curve, width, toward, covered in bounds:
        for h in crossings(curve, covered, GRID_NM / px, angle, offset):
            i = int(h)
            p = curve[i] + (h - i) * (curve[min(i + 1, len(curve) - 1)] - curve[i])
            t = curve[min(i + half, len(curve) - 1)] - curve[max(i - half, 0)]
            if not np.hypot(*t):
                continue
            nrm = np.array([-t[1], t[0]]) / np.hypot(*t)
            if nrm @ toward[i] < 0:
                nrm = -nrm
            c = p + nrm * width[i] / 2 / px                   # halfway to the other dark line
            if not (20 <= c[0] < W - 20 and 20 <= c[1] < H - 20):
                continue
            m = along(img, px, c, nrm)
            out.append((g, m["reason"] == "", m["sep"]))
    return out


def part3(ctx):
    images, E, pool = ctx["images"], ctx["expert"], ctx["pool"]
    n_grids = 2 if ctx["smoke"] else N_GRIDS
    rows = []
    for n in images:
        img, _, px = S.image(n)
        d = E[n]
        # check: with the ruler's own direction the function must give the ruler's own values
        for _, r in d[d.used].iloc[::40].iterrows():
            m = along(img, px, (r.x, r.y), (r.nx, r.ny))
            assert abs(m["sep"] - r.sep) < 1e-6, f"TEM {n}: replica {m['sep']:.3f} vs ruler {r.sep:.3f}"
        bounds = boundaries(d, ctx["lines"][n], px)
        hits = [h for part in pool.map(intercept_job, [(n, g, bounds) for g in range(n_grids)]) for h in part]
        t = pd.DataFrame(hits, columns=["grid", "used", "sep"])
        oi = t.sep[t.used].to_numpy()
        direct = d.sep[d.used].to_numpy()
        h_of = lambda v: float(len(v) / (1 / v).sum())
        per_grid = [8 / (3 * np.pi) * h_of(g.sep[g.used].to_numpy()) for _, g in t.groupby("grid")]
        row = dict(image=f"TEM {n}", px_nm=round(px, 4), n_direct=len(direct), n_intercepts=len(oi),
                   intercept_rej_pct=100 * float(1 - t.used.mean()), direct_rej_pct=100 * float(1 - d.used.mean()),
                   direct_arithmetic=float(direct.mean()), intercept_harmonic=h_of(oi),
                   T_direct=float(np.pi / 4 * direct.mean()), T_intercept=8 / (3 * np.pi) * h_of(oi),
                   T_intercept_grid_sd=float(np.std(per_grid)),
                   T_direct_no_below_2px=float(np.pi / 4 * direct[direct >= 2 * px].mean()),
                   T_intercept_no_below_2px=8 / (3 * np.pi) * h_of(oi[oi >= 2 * px]),
                   n_intercept_below_2px=int((oi < 2 * px).sum()),
                   direct_harmonic=h_of(direct), intercept_arithmetic=float(oi.mean()),
                   direct_median=med(direct), intercept_median=med(oi))
        row["diff_nm"] = row["T_intercept"] - row["T_direct"]
        row["agree"] = bool(abs(row["diff_nm"]) < 15)
        rows.append(row)
        log(f"P3 TEM {n}: direct {row['T_direct']:.1f}, intercept {row['T_intercept']:.1f} "
            f"(diff {row['diff_nm']:+.1f}; {len(oi)} intercepts, {row['intercept_rej_pct']:.0f}% rejected); "
            f"without < 2 px {row['T_intercept_no_below_2px']:.1f} vs {row['T_direct_no_below_2px']:.1f}; "
            f"harmonic no factor: intercept {row['intercept_harmonic']:.1f} ruler {row['direct_harmonic']:.1f}")
    pd.DataFrame(rows).to_csv(ctx["out"] / "intercepts.csv", index=False, float_format="%.4f")
    ctx["results"]["G19"] = dict(agree_all=bool(all(r["agree"] for r in rows)),
                                 diff_nm={r["image"]: r["diff_nm"] for r in rows})
    log("P3 G19", ctx["results"]["G19"])
    ctx["fig"]["p3"] = pd.DataFrame(rows)


# ------------------------------------------------------------------ part 4
def corr_curv(d):
    a = d[d.used & np.isfinite(d.curv)]
    return (float(spearmanr(a.curv, a.sep)[0]), len(a)) if len(a) > 10 else (np.nan, len(a))


def part4(ctx):
    rows, dist = [], {}
    for n in ctx["images"]:
        r, m = corr_curv(ctx["expert"][n])
        rr = np.array([corr_curv(d)[0] for d in ctx["random"][n]])
        rr = rr[np.isfinite(rr)]
        p95 = float(np.percentile(np.abs(rr), 95))
        dist[n] = rr
        rows.append(dict(image=f"TEM {n}", px_nm=round(S.image(n)[2], 4), n_positions=m, spearman=r,
                         random_median=float(np.median(rr)), random_lo=float(np.percentile(rr, 2.5)),
                         random_hi=float(np.percentile(rr, 97.5)), random_abs_p95=p95, n_draws=len(rr),
                         exceeds=bool(abs(r) > p95),
                         median_curv_per_um=float(np.nanmedian(ctx["expert"][n].curv))))
        log(f"P4 TEM {n}: correlation {r:+.3f} (n {m}), random |r| p95 {p95:.3f}, median {np.median(rr):+.3f}")
    pd.DataFrame(rows).to_csv(ctx["out"] / "curvature.csv", index=False, float_format="%.4f")
    passing = [x for x in rows if x["exceeds"]]
    real = len(passing) >= 3
    ctx["results"]["G20"] = dict(real=bool(real), images_exceeding=len(passing),
                                 which={x["image"]: x["spearman"] for x in passing},
                                 thins_where_curved=bool(real and all(x["spearman"] < 0 for x in passing)))
    log("P4 G20", ctx["results"]["G20"])
    ctx["fig"]["p4"] = dict(rows=pd.DataFrame(rows), dist=dist)


# ------------------------------------------------------------------ part 5
def part5(ctx):
    rows, curves = [], {}
    lags = range(1, 41)
    for n in ctx["images"]:
        px = S.image(n)[2]
        e = ctx["expert"][n]
        er = long_r(e)
        rnd = np.array([long_r(d) for d in ctx["random"][n]])
        rnd = rnd[np.isfinite(rnd)]
        rows.append(dict(image=f"TEM {n}", px_nm=round(px, 4), set="expert line (post hoc)", R=er,
                         random_p50=float(np.median(rnd)), random_p95=float(np.percentile(rnd, 95)),
                         n_draws=len(rnd), above=bool(er > 0 and er > np.percentile(rnd, 95))))
        log(f"P5 TEM {n} expert (post hoc): R {er:+.3f}, random p95 {np.percentile(rnd, 95):+.3f}")
        ops = ctx["operator"].get(n)
        if not ops:
            continue
        each = [long_r(d) for _, d in ops]
        shapes = [[g[["x", "y"]].to_numpy(float) for _, g in d.groupby("piece")] for _, d in ops]
        n_draws = 3 if ctx["smoke"] else N_DRAWS_OP
        jobs = [(n, 5, k, shapes[k % len(shapes)]) for k in range(n_draws)]
        rdata = [d for _, d in ctx["pool"].map(random_job, jobs, chunksize=2)]
        rop = np.array([long_r(d) for d in rdata])
        rop = rop[np.isfinite(rop)]
        r_op, p95 = float(np.mean(each)), float(np.percentile(rop, 95))
        tree = cKDTree(e[["x", "y"]].to_numpy(float) * px)
        overlap = np.mean([np.mean(tree.query(d[["x", "y"]].to_numpy(float) * px)[0] <= 100) for _, d in ops])
        for (name, d), v in zip(ops, each):
            rows.append(dict(image=f"TEM {n}", px_nm=round(px, 4), set=name, R=v, random_p95=p95,
                             above=bool(v > p95), length_um=len(d) * STEP))
        rows.append(dict(image=f"TEM {n}", px_nm=round(px, 4), set="operator mean of 5", R=r_op,
                         random_p50=float(np.median(rop)), random_p95=p95, n_draws=len(rop),
                         above=bool(r_op > 0 and r_op > p95), share_within_100nm_of_expert=float(overlap),
                         p_value=float((1 + (rop >= r_op).sum()) / (1 + len(rop)))))
        curves[n] = dict(expert=acf(e, lags), operator=np.nanmean([acf(d, lags) for _, d in ops], axis=0),
                         random=np.array([acf(d, lags) for d in rdata]))
        log(f"P5 TEM {n} operator: R {r_op:+.3f} (each " + " ".join(f"{v:+.2f}" for v in each)
            + f"), random p50 {np.median(rop):+.3f} p95 {p95:+.3f}; {100 * overlap:.0f}% within 100 nm of expert")
    T = pd.DataFrame(rows)
    T.to_csv(ctx["out"] / "longrange.csv", index=False, float_format="%.4f")
    op = T[T["set"] == "operator mean of 5"]
    confirmed = bool(len(op) == 2 and op.above.all())
    ctx["results"]["G21"] = dict(confirmed=confirmed, operator={r.image: dict(R=r.R, random_p95=r.random_p95,
                                                                             above=bool(r.above))
                                                                for r in op.itertuples()})
    log("P5 G21", ctx["results"]["G21"])
    ctx["fig"]["p5"] = curves


# ------------------------------------------------------------------ figure 28
def ticks(ax, numbers):
    ax.set_xticks(range(len(numbers)), [f"TEM {n}\n{GROUP[n].split()[0]} nm" for n in numbers], fontsize=8)
    k = sum(GROUP[n] == "3.38 nm" for n in numbers)
    if 0 < k < len(numbers):
        ax.axvline(k - 0.5, color=COL["muted"], lw=0.8, ls=":")


def figure(F, path):
    fig = plt.figure(figsize=(17, 9.5), facecolor=COL["bg"])
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.27)
    colours = dict(a=COL["B"], b="#eb6834", c="#008300")

    if "p1" in F and F["p1"]["profile"]:
        ax = fig.add_subplot(gs[0, 0])
        p = F["p1"]["profile"]
        w = np.abs(p["grid"]) <= 180
        ax.plot(p["grid"][w], p["raw"][w], color=COL["R"], lw=1, label="brightness across the line")
        ax.plot(p["grid"][w], p["smooth"][w], color=COL["ink"], lw=1.6, label="smoothed")
        for t, name in ((p["start_left_nm"], "where the two fits start"), (p["start_right_nm"], None)):
            ax.axvline(t, color=colours["a"], ls=":", lw=2, label=name)
        ax.axvline(p["fit_left_nm"], color=colours["b"], lw=2, label="where they end")
        ax.axvline(p["fit_right_nm"], color=colours["b"], lw=2, ls="--")
        ax.set_title(f"1. A {p['sep']:.1f} nm reading (TEM {p['image']}): both fits end on one dip",
                     loc="left", fontsize=10)
        ax.set_xlabel("distance across the membrane (nm)")
        ax.set_ylabel("grey level (lower = darker)")
        ax.legend(frameon=False, fontsize=8)
        S.style(ax)

    if "p2" in F:
        R = F["p2"]["rows"]
        e = R[(R.source == "expert line") & ~R.image.str.endswith("(TRAIN)")]
        ax = fig.add_subplot(gs[0, 1])
        x = np.arange(len(e))
        ax.vlines(x, e.bound_median_low, e.bound_median_high, color=COL["R"], lw=7, alpha=0.3,
                  label="outer range (rejected all thinner / all thicker)")
        ax.plot(x - 0.1, e.raw_median, "o", ms=8, color=colours["a"], label="median of accepted readings")
        ax.plot(x + 0.1, e.imputed_median, "D", ms=7, color=colours["b"],
                label="with rejected places filled from neighbours")
        ticks(ax, [i.split()[1] for i in e.image])
        ax.set_ylabel("median SEPARATION (nm)")
        ax.set_title("2. What the rejected places could do to the median", loc="left", fontsize=10)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.35 * (hi - lo))
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        S.style(ax)
        rates = F["p2"]["rates"]
        ax = fig.add_subplot(gs[0, 2])
        for i, (name, g) in enumerate(rates.groupby("image", sort=False)):
            ax.plot(g.band, g.rej_pct, "o-", color=colours["a"], alpha=0.85, lw=1.4)
            ax.plot(g.band, g.random_rej_pct, "o--", color=COL["R"], alpha=0.8, lw=1.1)
            ax.annotate(name.split()[1], (4.08, g.rej_pct.iloc[-1]), fontsize=8, va="center")
        ax.plot([], [], "o-", color=colours["a"], label="expert lines")
        ax.plot([], [], "o--", color=COL["R"], label="random lines")
        ax.set_xticks([1, 2, 3, 4], ["thinnest\nquarter", "2nd", "3rd", "thickest\nquarter"])
        ax.set_xlim(0.8, 4.35)
        ax.set_ylabel("positions rejected (%)")
        ax.set_title("2. Rejection against local separation (one line per image)", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        S.style(ax)

    if "p3" in F:
        t = F["p3"]
        ax = fig.add_subplot(gs[1, 0])
        x = np.arange(len(t))
        ax.fill_between([], [], [])
        for k, v in enumerate(t.T_direct):
            ax.fill_between([k - 0.3, k + 0.3], v - 15, v + 15, color=colours["a"], alpha=0.15, lw=0)
        ax.plot(x - 0.1, t.T_direct, "o", ms=8, color=colours["a"], label="our ruler x π/4")
        ax.plot(x + 0.1, t.T_intercept, "D", ms=7, color=colours["c"], label="orthogonal intercepts x 8/(3π)")
        ticks(ax, [i.split()[1] for i in t.image])
        ax.set_ylabel("corrected thickness-like value (nm)")
        ax.set_title("3. Ruler against the stereology method (band: ±15 nm)", loc="left", fontsize=10)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.2 * (hi - lo))
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        S.style(ax)

    if "p4" in F:
        t, dist = F["p4"]["rows"], F["p4"]["dist"]
        ax = fig.add_subplot(gs[1, 1])
        ns = [i.split()[1] for i in t.image]
        for k, n in enumerate(ns):
            body = ax.violinplot(dist[n], [k], widths=0.7, showextrema=False)["bodies"][0]
            body.set_facecolor(COL["R"]); body.set_alpha(0.35); body.set_edgecolor("none")
        ax.plot(range(len(ns)), t.spearman, "o", ms=9, color=colours["a"], label="expert line")
        ax.plot([], [], "s", ms=9, color=COL["R"], alpha=0.35, label="100 random lines")
        ax.axhline(0, color=COL["ink"], lw=0.8)
        ticks(ax, ns)
        ax.set_ylabel("correlation, curvature vs separation")
        ax.set_title("4. Does it get thinner where it bends? (below 0 = yes)", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        S.style(ax)

    if F.get("p5"):
        sub = gs[1, 2].subgridspec(len(F["p5"]), 1, hspace=0.5)
        for k, (n, c) in enumerate(F["p5"].items()):
            ax = fig.add_subplot(sub[k])
            lag = np.arange(1, 41) * 25
            lo, mid, hi = np.nanpercentile(c["random"], [5, 50, 95], axis=0)
            ax.fill_between(lag, lo, hi, color=COL["R"], alpha=0.3, lw=0, label="random lines (90%)")
            ax.axvspan(200, 500, color="#e4e3df", alpha=0.6, lw=0, zorder=0)
            ax.plot(lag, c["operator"], color=colours["a"], lw=2, label="operator's own tracings (mean of 5)")
            ax.plot(lag, c["expert"], color="#eb6834", lw=1.4, ls="--", label="expert line (post hoc)")
            ax.axhline(0, color=COL["ink"], lw=0.8)
            ax.set_title(("5. Similarity of places a distance apart: " if k == 0 else "") + f"TEM {n}",
                         loc="left", fontsize=10)
            ax.set_ylabel("correlation")
            if k == len(F["p5"]) - 1:
                ax.set_xlabel("distance along the line (nm); shaded 200-500 nm is tested")
            if k == 0:
                ax.legend(frameon=False, fontsize=7)
            S.style(ax)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=COL["bg"])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    assert json.loads((OUT / "criteria_measure5.json").read_text())["written_before_running"]
    out = OUT / "smoke" if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    images = ("17",) if args.smoke else TRAIN
    t0 = time.time()
    log("start measure5_v1", "args", sys.argv[1:], "seed", SEED, "output", out)
    failed = []
    with Pool(S.WORKERS) as pool:
        ctx = dict(out=out, images=images, pool=pool, smoke=args.smoke, results={}, fig={}, expert={}, lines={},
                   operator={}, random={})
        for n in images:
            ctx["lines"][n] = S.expert_lines(n)
            ctx["expert"][n] = positions(n, ctx["lines"][n], curv=True)
            ops = operator_tracings(n)
            if ops:
                ctx["operator"][n] = ops

        def run(name, part):
            t = time.time()
            try:
                part(ctx)
                log(f"{name} done in {time.time() - t:.0f} s")
            except Exception:
                failed.append(name)
                log(f"{name} FAILED\n{traceback.format_exc()}")

        run("part1", part1)
        n_draws = 3 if args.smoke else N_DRAWS
        t = time.time()
        for n in images:
            jobs = [(n, 0, k, ctx["lines"][n]) for k in range(n_draws)]
            ctx["random"][n] = [d for _, d in pool.map(random_job, jobs, chunksize=1)]
            log(f"random lines TEM {n}: {n_draws} draws")
        log(f"random lines done in {time.time() - t:.0f} s")
        for name, part in (("part2", part2), ("part3", part3), ("part4", part4), ("part5", part5)):
            run(name, part)
    ctx["results"]["failed_parts"] = failed
    (out / "results_measure5.json").write_text(json.dumps(ctx["results"], indent=1))
    figure(ctx["fig"], out / "figure28_measure5.png")
    log(f"end measure5_v1, {time.time() - t0:.0f} s; failed parts: {failed}; files in {out}: subpixel_census.csv, "
        "subpixel_readings.csv, rejection_bias.csv, intercepts.csv, curvature.csv, longrange.csv, "
        "results_measure5.json, figure28_measure5.png")


if __name__ == "__main__":
    main()
