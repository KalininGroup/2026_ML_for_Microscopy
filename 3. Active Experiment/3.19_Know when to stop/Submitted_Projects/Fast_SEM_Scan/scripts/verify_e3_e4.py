#!/usr/bin/env python
"""Independent verification of E3 (reliability check) and E4 (stop rule) outputs.

Pure numpy / csv / json.  Imports nothing from the project (src/ours) or the starter package.
Run from the repository root:

  python scripts/verify_e3_e4.py --e3 results/e3 --e4 results/e4 --e4-bse results/e4_bse_low_bse_high \
      --data data/processed --cache-root cache/probs [--sample N]

Checks
  1  features, estimates and errors recomputed from the cached probability maps and the labels
  2  risk-model selection and ridge fit recomputed from calibration.csv alone; applied to heldout.csv
  3  stop-rule decisions recomputed from heldout.csv alone, compared with policy_results.csv / decision_log.csv
  4  summary numbers recomputed with an own aggregation, compared with summary.json / table3.md

Specification used (PREREGISTRATION.md s.2,5,6,7,8; logs/e3_choices_before_run.md; logs/e4_choices_before_run.md),
plus the conventions this script had to pin down (see CONVENTIONS below; each is printed in the report).
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import time

import numpy as np

TOL_PP = 5.0            # tolerance (pp), accept iff predicted error <= TOL_PP
THR = 0.5               # fraction threshold
R_SEARCH = 32           # +-32 px search window
PEAK_MIN = 0.3          # alignment accepted if NCC peak >= 0.3 and not on the window edge
EXACT = 1e-9            # equality on count-based fractions
LOOSE = 1e-6            # equality where float summation order may differ (sdc, tta_spread)
SELECTABLE = ["uncertain_share", "thr_sens", "boundary_len", "sdc", "tta_spread", "disagree_frac", "disagree_pixels"]
DISAGREE = ["disagree_frac", "disagree_pixels"]
STARTER = ["starter_stability", "starter_noise", "starter_contrast"]
TIE_EPS = 1e-12
LEVEL_SHARE = {"B0": None, "B1": 0.0, "B25": 0.25, "B50": 0.5, "B100": 1.0}   # None = no extra view at all

CONVENTIONS = [
    "NCC: template = central (N-64)x(M-64) window of the ADDED view's map, slid over the bse_low map within +-32 px; "
    "Pearson correlation per shift; shift s means added[y] <-> bse_low[y+s]; ok iff peak >= 0.3 and |dy|,|dx| < 32",
    "pixel fusion: each added view shifted by its s (out[y] = map[y-s]), pixels shifted in from outside are missing; "
    "fused map = per-pixel mean of the views present there, full 1024x1024 frame",
    "fraction_mean mode (any pair failed): estimate and map features = mean over the unshifted per-view maps",
    "disagree_frac = |mean of per-view BSE fractions - f(se_low)| (unshifted full-frame fractions)",
    "disagree_pixels = share of differing masks over the pixels where the shifted se_low map exists; BSE mask = "
    "bse_low (2-view state) or per-pixel mean of bse_low and shifted bse_high (3-view state); a failed pair uses shift 0",
    "tta_spread = population std (ddof 0) of the 8 member fractions, averaged over the state's views",
]


# ----------------------------------------------------------------------------------------------------------------
# small utilities
# ----------------------------------------------------------------------------------------------------------------
def fnum(x):
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    x = x.strip()
    if x == "" or x.lower() in ("none", "nan", "null"):
        return None
    return float(x)


def fbool(x):
    if isinstance(x, bool):
        return x
    x = str(x).strip()
    if x in ("True", "true", "1"):
        return True
    if x in ("False", "false", "0"):
        return False
    return None


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def peak_memory_mb():
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            fn = k32.K32GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            if not fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return float("nan")
            return pmc.PeakWorkingSetSize / 2 ** 20
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return float("nan")


class Cmp:
    """Collects comparisons of one quantity: count, failures, largest absolute difference."""

    def __init__(self, name, tol=EXACT, kind="num"):
        self.name, self.tol, self.kind = name, tol, kind
        self.n = 0
        self.fails = []
        self.maxdiff = 0.0
        self.worst = None

    def num(self, key, mine, theirs):
        self.n += 1
        mine, theirs = fnum(mine), fnum(theirs)
        if mine is None or theirs is None or (isinstance(mine, float) and math.isnan(mine)) \
                or (isinstance(theirs, float) and math.isnan(theirs)):
            m_missing = mine is None or math.isnan(mine)
            t_missing = theirs is None or math.isnan(theirs)
            if m_missing and t_missing:
                return True
            self.fails.append((key, mine, theirs, "missing on one side"))
            return False
        d = abs(mine - theirs)
        if self.worst is None or d > self.maxdiff:
            self.maxdiff, self.worst = max(d, self.maxdiff), key
        if d > self.tol:
            self.fails.append((key, mine, theirs, d))
            return False
        return True

    def eq(self, key, mine, theirs):
        self.kind = "eq"
        self.n += 1
        if mine != theirs:
            self.fails.append((key, mine, theirs, "differs"))
            return False
        return True

    @property
    def ok(self):
        return not self.fails

    def line(self):
        if self.kind == "eq":
            return "    %-34s n=%-5d mismatches=%-4d %s" % (self.name, self.n, len(self.fails), "ok" if self.ok else "FAIL")
        return "    %-34s n=%-5d fails=%-4d max|diff|=%.3g (tol %.0e)%s%s" % (
            self.name, self.n, len(self.fails), self.maxdiff, self.tol, "" if self.ok else "  FAIL",
            "" if self.worst is None or self.maxdiff == 0 else "  at %s" % (self.worst,))


class Check:
    def __init__(self, title):
        self.title = title
        self.cmps = {}
        self.notes = []

    def c(self, name, tol=EXACT):
        if name not in self.cmps:
            self.cmps[name] = Cmp(name, tol)
        return self.cmps[name]

    @property
    def ok(self):
        return all(c.ok for c in self.cmps.values())

    def report(self, max_fail_lines=12):
        n = sum(c.n for c in self.cmps.values())
        nf = sum(len(c.fails) for c in self.cmps.values())
        md = max([c.maxdiff for c in self.cmps.values() if c.kind == "num"] or [0.0])
        print("%s  %s   comparisons=%d mismatches=%d largest |diff|=%.3g" % ("PASS" if self.ok else "FAIL",
                                                                              self.title, n, nf, md))
        for c in self.cmps.values():
            if c.n:
                print(c.line())
        for c in self.cmps.values():
            for f in c.fails[:max_fail_lines]:
                print("      mismatch %s: %s  mine=%r  file=%r  (%s)" % (c.name, f[0], f[1], f[2], f[3]))
            if len(c.fails) > max_fail_lines:
                print("      ... %d more mismatches of %s" % (len(c.fails) - max_fail_lines, c.name))
        for s in self.notes:
            print("    note: " + s)


# ----------------------------------------------------------------------------------------------------------------
# check 1: maps -> features
# ----------------------------------------------------------------------------------------------------------------
def map_features(p):
    """p: float64 map without NaN. Fraction and the four map features."""
    n = p.size
    m = p > THR
    cnt = int(np.count_nonzero(m))
    out = {"fraction": cnt / n,
           "uncertain_share": int(np.count_nonzero((p > 0.3) & (p < 0.7))) / n,
           "thr_sens": int(np.count_nonzero(p > 0.4)) / n - int(np.count_nonzero(p > 0.6)) / n,
           "boundary_len": (int(np.count_nonzero(m[:, 1:] != m[:, :-1])) +
                            int(np.count_nonzero(m[1:, :] != m[:-1, :]))) / n}
    den = float(p.sum()) + cnt
    out["sdc"] = 2.0 * float(p[m].sum()) / den if den > 0 else 0.0
    del m
    return out


def ncc_align(mov, ref, R=R_SEARCH):
    """Template = central window of `mov`; Pearson correlation with the `ref` window at every shift in +-R.
    Returns (dy, dx, peak): mov[y] corresponds to ref[y + (dy, dx)]."""
    N, M = ref.shape
    T = mov[R:N - R, R:M - R]
    Tz = T - T.mean()
    tn = math.sqrt(float((Tz * Tz).sum()))
    Tp = np.zeros((N, M))
    Tp[R:N - R, R:M - R] = Tz
    del T, Tz
    # corr[s] = sum_y Tp[y] * ref[y + s]; for |s| <= R the index y+s never leaves the frame, so no padding is needed
    corr = np.fft.irfft2(np.conj(np.fft.rfft2(Tp)) * np.fft.rfft2(ref), s=(N, M))
    del Tp
    d = np.arange(-R, R + 1)
    cross = corr[np.ix_(d % N, d % M)]
    del corr
    n = (N - 2 * R) * (M - 2 * R)
    y0, y1, x0, x1 = R + d, N - R + d, R + d, M - R + d
    sums = []
    for q in (ref, ref * ref):
        C = np.zeros((N + 1, M + 1))
        C[1:, 1:] = q.cumsum(0).cumsum(1)
        sums.append(C[np.ix_(y1, x1)] - C[np.ix_(y0, x1)] - C[np.ix_(y1, x0)] + C[np.ix_(y0, x0)])
        del C
    var_n = sums[1] - sums[0] ** 2 / n
    with np.errstate(invalid="ignore", divide="ignore"):
        ncc = cross / (tn * np.sqrt(var_n))
    if not np.isfinite(ncc).any():
        return 0, 0, float("nan")
    k = int(np.nanargmax(ncc))
    i, j = divmod(k, 2 * R + 1)
    return int(d[i]), int(d[j]), float(ncc[i, j])


def place(acc, cnt, m, s):
    """acc[y] += m[y - s] where defined; cnt counts the contributions. Returns the valid mask slices."""
    dy, dx = s
    N, M = m.shape
    ys, xs = slice(max(0, dy), min(N, N + dy)), slice(max(0, dx), min(M, M + dx))
    ys2, xs2 = slice(max(0, -dy), min(N, N - dy)), slice(max(0, -dx), min(M, M - dx))
    acc[ys, xs] += m[ys2, xs2]
    if cnt is not None:
        cnt[ys, xs] += 1.0
    return ys, xs


def compute_group(model_dir, roi, states, meta, ref_frac, pairs_log):
    """All requested states of one (model, region). Holds at most ~6 full-frame float64 arrays."""
    views_needed = []
    for st in states:
        for v in st.split("+"):
            if v not in views_needed:
                views_needed.append(v)
    entries = meta["entries"]
    maps, per_view, spread, align = {}, {}, {}, {}
    for v in views_needed:
        maps[v] = np.load(os.path.join(model_dir, "%s__%s.npy" % (roi, v))).astype(np.float64)
        per_view[v] = map_features(maps[v])
        mf = np.asarray(entries["%s__%s" % (roi, v)]["member_fraction_p50"], dtype=np.float64)
        spread[v] = float(np.std(mf))
        e = entries["%s__%s" % (roi, v)]
        per_view[v]["meta_p40"], per_view[v]["meta_p50"], per_view[v]["meta_p60"] = (
            e.get("fraction_p40"), e.get("fraction_p50"), e.get("fraction_p60"))
        per_view[v]["n_members"] = len(mf)
    a = maps["bse_low"]
    for v in views_needed:
        if v == "bse_low":
            continue
        dy, dx, peak = ncc_align(maps[v], a)
        ok = (not math.isnan(peak)) and peak >= PEAK_MIN and abs(dy) < R_SEARCH and abs(dx) < R_SEARCH
        align[v] = (dy, dx, peak, ok)
        pairs_log.append((model_dir, roi, v, dy, dx, peak, ok))
    out = {}
    for st in states:
        views = st.split("+")
        r = {}
        if len(views) == 1:
            r["mode"] = "single"
            f = per_view[views[0]]
            r["estimate"] = f["fraction"]
            for k in ("uncertain_share", "thr_sens", "boundary_len", "sdc"):
                r[k] = f[k]
        elif all(align[v][3] for v in views[1:]):
            r["mode"] = "pixel"
            acc = a.copy()
            cnt = np.ones_like(a)
            for v in views[1:]:
                place(acc, cnt, maps[v], align[v][:2])
            F = acc / cnt
            del acc, cnt
            f = map_features(F)
            del F
            r["estimate"] = f["fraction"]
            for k in ("uncertain_share", "thr_sens", "boundary_len", "sdc"):
                r[k] = f[k]
        else:
            r["mode"] = "fraction_mean"
            r["estimate"] = float(np.mean([per_view[v]["fraction"] for v in views]))
            for k in ("uncertain_share", "thr_sens", "boundary_len", "sdc"):
                r[k] = float(np.mean([per_view[v][k] for v in views]))
        r["tta_spread"] = float(np.mean([spread[v] for v in views]))
        bse = [v for v in views if v.startswith("bse")]
        se = [v for v in views if v.startswith("se")]
        if bse and se:
            sv = se[0]
            r["disagree_frac"] = abs(float(np.mean([per_view[v]["fraction"] for v in bse])) - per_view[sv]["fraction"])
            s_se = align[sv][:2] if align[sv][3] else (0, 0)
            sacc = np.zeros_like(a)
            ys, xs = place(sacc, None, maps[sv], s_se)
            valid = np.zeros(a.shape, bool)
            valid[ys, xs] = True
            smask = (sacc > THR) & valid
            del sacc
            if bse == ["bse_low"]:
                bmask = a > THR
            else:
                bacc = a.copy()
                bcnt = np.ones_like(a)
                for v in bse[1:]:
                    place(bacc, bcnt, maps[v], align[v][:2] if align[v][3] else (0, 0))
                bmask = (bacc / bcnt) > THR
                del bacc, bcnt
            r["disagree_pixels"] = int(np.count_nonzero((bmask != smask) & valid)) / int(np.count_nonzero(valid))
            del valid, smask, bmask
        else:
            r["disagree_frac"] = None
            r["disagree_pixels"] = None
        r["reference_fraction"] = ref_frac
        r["signed_error_pp"] = (r["estimate"] - ref_frac) * 100.0
        r["error_pp"] = abs(r["estimate"] - ref_frac) * 100.0
        out[st] = r
    fr = {v: per_view[v]["fraction"] for v in views_needed}
    meta_chk = {v: (per_view[v]["meta_p40"], per_view[v]["meta_p50"], per_view[v]["meta_p60"],
                    per_view[v]["thr_sens"], per_view[v]["n_members"]) for v in views_needed}
    del maps, a
    return out, fr, meta_chk


def pick_sample(keys, n):
    if n is None or n >= len(keys):
        return list(keys)
    idx = np.unique(np.linspace(0, len(keys) - 1, n).round().astype(int))
    return [keys[i] for i in idx]


def check1(args, cal_rows, ho_rows, inner_seed, index, refs, st):
    chk = Check("CHECK 1  features and errors recomputed from the raw probability maps and labels")
    cols = ["estimate", "reference_fraction", "error_pp", "signed_error_pp", "uncertain_share", "thr_sens",
            "boundary_len", "sdc", "tta_spread", "disagree_frac", "disagree_pixels"]
    tol = {"error_pp": 1e-7, "signed_error_pp": 1e-7, "sdc": LOOSE, "tta_spread": LOOSE}
    groups = {}
    for r in cal_rows:
        md = os.path.join(args.cache_root, r["inner_model"], "seed%d" % inner_seed)
        groups.setdefault(("calibration", md, r["roi"]), []).append(r)
    for r in ho_rows:
        md = os.path.join(args.cache_root, r["fold"], "seed%s" % r["seed"])
        groups.setdefault(("heldout", md, r["roi"]), []).append(r)
    keys = sorted(groups)
    if args.sample is not None:
        keys = [k for t in ("calibration", "heldout") for k in pick_sample([k for k in keys if k[0] == t], args.sample)]
    metas = {}
    pairs_log = []
    covered = {}
    not_covered = {}
    st["se_low_fraction_outer"] = {}
    meta_c = chk.c("meta.json fraction_p50 vs map", EXACT)
    meta_t = chk.c("meta.json p40-p60 vs map thr_sens", EXACT)
    meta_n = Cmp("meta.json 8 members", 0)
    t0 = time.time()
    for k in keys:
        table, md, roi = k
        rows = groups[k]
        if md not in metas:
            metas = {md: read_json(os.path.join(md, "meta.json"))}   # one meta at a time
        states = sorted({r["state"] for r in rows}, key=lambda s: s.count("+"))
        res, fr, mchk = compute_group(md, roi, states, metas[md], refs[roi], pairs_log)
        for v, (p40, p50, p60, thr, nmem) in mchk.items():
            meta_c.num((md, roi, v), fr[v], p50)
            if p40 is not None and p60 is not None:
                meta_t.num((md, roi, v), thr, p40 - p60)
            meta_n.eq((md, roi, v), nmem, 8)
        if table == "heldout" and "se_low" in fr:
            st["se_low_fraction_outer"][(rows[0]["seed"], roi)] = fr["se_low"]
        for r in rows:
            mine = res[r["state"]]
            key = "%s %s %s %s" % (table, r.get("seed", r.get("inner_model")), r["state"], roi)
            chk.c("%s mode" % table).eq(key, mine["mode"], r["mode"])
            for c in cols:
                chk.c("%s %s" % (table, c), tol.get(c, EXACT)).num(key, mine[c], r.get(c))
            if table == "heldout" and r.get("within_tolerance") not in (None, ""):
                chk.c("heldout within_tolerance").eq(key, fnum(r["error_pp"]) <= TOL_PP, fbool(r["within_tolerance"]))
            ck = (table, r["state"], r["mode"])
            covered[ck] = covered.get(ck, 0) + 1
    if meta_n.fails:
        chk.notes.append("meta.json entries without exactly 8 member fractions: %d" % len(meta_n.fails))
    all_counts = {}
    for t, rows in (("calibration", cal_rows), ("heldout", ho_rows)):
        for r in rows:
            ck = (t, r["state"], r["mode"])
            all_counts[ck] = all_counts.get(ck, 0) + 1
    for ck, n in sorted(all_counts.items()):
        if covered.get(ck, 0) < n:
            not_covered[ck] = n - covered.get(ck, 0)
    n_ok = sum(1 for p in pairs_log if p[6])
    peaks = [p[5] for p in pairs_log if not math.isnan(p[5])]
    margin = min([abs(p - PEAK_MIN) for p in peaks] or [float("nan")])
    chk.notes.append("alignment pairs computed: %d (ok %d, failed %d: %s); smallest |peak - 0.3| = %.4f"
                     % (len(pairs_log), n_ok, len(pairs_log) - n_ok,
                        "; ".join("%s %s %s (%d,%d) peak %.3f%s" % (os.path.basename(os.path.dirname(p[0])) + "/" +
                                                                    os.path.basename(p[0]), p[1], p[2], p[3], p[4],
                                                                    p[5], " edge" if max(abs(p[3]), abs(p[4])) >= R_SEARCH else "")
                                  for p in pairs_log if not p[6]) or "none", margin))
    chk.notes.append("rows covered (table, state, mode: n): " + ", ".join(
        "%s/%s/%s: %d" % (ck[0], ck[1], ck[2], n) for ck, n in sorted(covered.items())))
    chk.notes.append("rows NOT covered: " + (", ".join("%s/%s/%s: %d" % (ck[0], ck[1], ck[2], n)
                                                       for ck, n in sorted(not_covered.items())) or "none"))
    chk.notes.append("map groups processed: %d in %.1f s" % (len(keys), time.time() - t0))
    st["pairs_log"] = pairs_log
    return chk


# ----------------------------------------------------------------------------------------------------------------
# check 2: ridge risk models
# ----------------------------------------------------------------------------------------------------------------
class Ridge:
    def __init__(self, lam=1.0, lam0=1e-6, ddof=0, floor=1e-5, clip=True):
        self.lam, self.lam0, self.ddof, self.floor, self.clip = lam, lam0, ddof, floor, clip

    def fit(self, X, y):
        X = np.asarray(X, np.float64)
        y = np.asarray(y, np.float64)
        center = X.mean(0)
        scale = np.maximum(X.std(0, ddof=self.ddof), self.floor)
        Z = (X - center) / scale
        A = np.hstack([np.ones((len(y), 1)), Z])
        P = np.diag([self.lam0] + [self.lam] * Z.shape[1])
        coef = np.linalg.solve(A.T @ A + P, A.T @ y)
        return {"center": center, "scale": scale, "coef": coef}

    def predict(self, m, X):
        Z = (np.asarray(X, np.float64) - m["center"]) / m["scale"]
        p = m["coef"][0] + Z @ m["coef"][1:]
        return np.maximum(p, 0.0) if self.clip else p

    def loo(self, X, y):
        X = np.asarray(X, np.float64)
        y = np.asarray(y, np.float64)
        errs = []
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            m = self.fit(X[keep], y[keep])
            errs.append(abs(float(self.predict(m, X[i:i + 1])[0]) - y[i]))
        return float(np.mean(errs)), errs


def m0_loo(y):
    y = np.asarray(y, np.float64)
    errs = [abs(float(np.mean(np.delete(y, i))) - y[i]) for i in range(len(y))]
    return float(np.mean(errs)), errs


def select(cal, feats_avail, has_dis, rg):
    """cal: list of calibration rows (dicts) of one fold and state. Returns selection details."""
    y = [fnum(r["error_pp"]) for r in cal]
    cands = [[f] for f in feats_avail] + [[feats_avail[i], feats_avail[j]]
                                          for i in range(len(feats_avail)) for j in range(i + 1, len(feats_avail))]
    scores = []
    for fs in cands:
        X = [[fnum(r[f]) for f in fs] for r in cal]
        s, e = rg.loo(X, y)
        scores.append((fs, s, e))
    best = None
    for fs, s, e in scores:
        if best is None or s < best[1] - TIE_EPS:
            best = (fs, s, e)
    m0s, m0e = m0_loo(y)
    if has_dis:
        fb = [t for t in scores if t[0] == ["disagree_frac"]][0]
        fb_name, fb_score = "disagree_frac", fb[1]
    else:
        fb_name, fb_score = "M0", m0s
    use_best = best[1] < fb_score - TIE_EPS
    chosen_feats = best[0] if use_best else ([] if fb_name == "M0" else ["disagree_frac"])
    if chosen_feats:
        X = [[fnum(r[f]) for f in chosen_feats] for r in cal]
        model = rg.fit(X, y)
    else:
        model = {"center": np.zeros(0), "scale": np.zeros(0), "coef": np.array([float(np.mean(y))])}
    sorted_scores = sorted(s for _, s, _ in scores)
    gap = sorted_scores[1] - sorted_scores[0] if len(sorted_scores) > 1 else float("inf")
    return {"y": y, "candidates": scores, "best": best, "m0": (m0s, m0e, float(np.mean(y))),
            "fallback": fb_name, "fallback_score": fb_score, "use_best": use_best,
            "chosen_feats": chosen_feats, "chosen_name": "+".join(chosen_feats) if chosen_feats else "M0",
            "chosen_score": best[1] if use_best else fb_score, "model": model, "gap": gap,
            "margin_vs_fallback": fb_score - best[1]}


def model_predict(rg, feats, model, row):
    if not feats:
        return float(model["coef"][0])
    x = [[fnum(row[f]) for f in feats]]
    return float(rg.predict(model, x)[0])


def run_selection(cal_rows, risk, rg):
    out = {}
    for fold, fv in risk["folds"].items():
        for sname, sv in fv["states"].items():
            rows_by_roi = {r["roi"]: r for r in cal_rows if r["fold"] == fold and r["state"] == sname}
            cal = [rows_by_roi[roi] for roi in sv["calibration_rois"]]
            has_dis = ("se_low" in sname.split("+") or "se_high" in sname.split("+")) and \
                      any(v.startswith("bse") for v in sname.split("+"))
            feats = [f for f in SELECTABLE if has_dis or f not in DISAGREE]
            out[(fold, sname)] = select(cal, feats, has_dis, rg)
            out[(fold, sname)]["has_dis"] = has_dis
            out[(fold, sname)]["feats_avail"] = feats
            out[(fold, sname)]["cal"] = cal
    return out


def check2(cal_rows, ho_rows, risk, idx_specimen):
    chk = Check("CHECK 2  risk-model selection and ridge fit from calibration.csv; applied to heldout.csv")
    # ---- structural: calibration set of each fold
    for fold, fv in risk["folds"].items():
        held = fv["held_out_specimen"]
        train = [s for s in sorted(set(idx_specimen.values())) if s != held]
        expect = sorted(roi for roi, s in idx_specimen.items() if s in train)
        got = sorted(c["roi"] for c in fv["calibration_regions"])
        chk.c("calibration set = 8 training regions").eq(fold, got, expect)
        for c in fv["calibration_regions"]:
            other = [s for s in train if s != c["specimen"]]
            chk.c("calibration inner model = other train").eq((fold, c["roi"]), c["inner_model"],
                                                               "inner_" + other[0] if len(other) == 1 else None)
        for r in cal_rows:
            if r["fold"] == fold:
                other = [s for s in train if s != r["calibration_specimen"]]
                chk.c("calibration.csv inner model").eq((fold, r["state"], r["roi"]), r["inner_model"],
                                                        "inner_" + other[0])
    # ---- variants of the algebra
    variants = [("pop std, intercept penalty 1e-6, clip>=0 (as risk_models.json text)", Ridge(lam0=1e-6, ddof=0)),
                ("pop std, intercept unpenalised, clip>=0 (PREREGISTRATION wording)", Ridge(lam0=0.0, ddof=0)),
                ("sample std (ddof 1), intercept penalty 1e-6, clip>=0", Ridge(lam0=1e-6, ddof=1)),
                ("pop std, intercept penalty 1, clip>=0", Ridge(lam0=1.0, ddof=0)),
                ("pop std, intercept penalty 1e-6, no clip", Ridge(lam0=1e-6, ddof=0, clip=False))]
    vres = []
    for vname, rg in variants:
        sel = run_selection(cal_rows, risk, rg)
        mx_coef, mx_score, n_name = 0.0, 0.0, 0
        n_acc = 0
        n_exact = 0
        for (fold, sname), s in sel.items():
            fc = risk["folds"][fold]["states"][sname]["chosen"]
            exact = True
            if s["chosen_name"] != fc["model"]["name"]:
                n_name += 1
                exact = False
            else:
                dc = float(np.max(np.abs(np.asarray(fc["model"]["coefficients"]) - s["model"]["coef"])))
                mx_coef = max(mx_coef, dc)
                exact &= dc <= 1e-9
            for c in risk["folds"][fold]["states"][sname]["candidates"]:
                mine = [t for t in s["candidates"] if t[0] == c["features"]]
                if mine:
                    dsc = abs(mine[0][1] - c["loo_score_pp"])
                    mx_score = max(mx_score, dsc)
                    exact &= dsc <= 1e-9
            n_exact += int(exact)
            for r in ho_rows:
                if r["fold"] == fold and r["state"] == sname:
                    p = model_predict(rg, s["chosen_feats"], s["model"], r)
                    if (p <= TOL_PP) != fbool(r["accept_chosen"]):
                        n_acc += 1
        vres.append((vname, rg, sel, mx_coef, mx_score, n_name, n_acc, n_exact))
    print("  ridge algebra variants (fold-states reproduced exactly [chosen name, coefficients and every candidate's "
          "LOO score within 1e-9], max |coef diff| on chosen models, max |LOO score diff|, chosen-name mismatches, "
          "held-out accept mismatches):")
    for vname, rg, sel, mc, ms, nn, na, ne in vres:
        print("    %-72s exact %2d/%d  coef %.2e  score %.2e  names %d  accepts %d" % (vname, ne, len(sel), mc, ms, nn, na))
    best = max(vres, key=lambda t: t[7])   # first (documented) variant wins ties
    chk.notes.append("ridge variant used for the comparisons below (reproduces the most fold-states exactly): " + best[0])
    if best is not vres[0]:
        chk.notes.append("WARNING: the variant described in risk_models.json is not the one that reproduces the file best")
    lit = vres[1]
    chk.notes.append("spec-literal variant (intercept unpenalised): chosen-name mismatches %d, held-out accept "
                     "mismatches %d, max coef diff %.2e pp" % (lit[5], lit[6], lit[3]))
    rg, sel = best[1], best[2]
    # ---- detailed comparison
    for (fold, sname), s in sel.items():
        fv = risk["folds"][fold]["states"][sname]
        key = "%s %s" % (fold, sname)
        chk.c("has_disagreement").eq(key, s["has_dis"], fv["has_disagreement"])
        chk.c("available_features").eq(key, s["feats_avail"], fv["available_features"])
        chk.c("fallback").eq(key, s["fallback"], fv["fallback"])
        for y_m, y_f in zip(s["y"], fv["calibration_error_pp"]):
            chk.c("calibration_error_pp", 1e-12).num(key, y_m, y_f)
        fc = {tuple(c["features"]): c for c in fv["candidates"]}
        chk.c("candidate set").eq(key, sorted(tuple(t[0]) for t in s["candidates"]), sorted(fc))
        for fs, sc, errs in s["candidates"]:
            c = fc.get(tuple(fs))
            if c is None:
                continue
            chk.c("candidate LOO score", 1e-9).num(key + " " + "+".join(fs), sc, c["loo_score_pp"])
            for e_m, e_f in zip(errs, c["loo_abs_errors_pp"]):
                chk.c("candidate LOO |error| per region", 1e-9).num(key + " " + "+".join(fs), e_m, e_f)
        m0s, m0e, m0c = s["m0"]
        chk.c("M0 LOO score", 1e-9).num(key, m0s, fv["m0"]["loo_score_pp"])
        chk.c("M0 constant", 1e-12).num(key, m0c, fv["m0"]["model"]["coefficients"][0])
        ch = fv["chosen"]
        chk.c("chosen model").eq(key, s["chosen_name"], ch["model"]["name"])
        chk.c("fallback_used").eq(key, not s["use_best"], ch["fallback_used"])
        chk.c("best candidate").eq(key, "+".join(s["best"][0]), ch["best_candidate"])
        chk.c("best candidate LOO score", 1e-9).num(key, s["best"][1], ch["best_candidate_loo_score_pp"])
        chk.c("chosen LOO score", 1e-9).num(key, s["chosen_score"], ch["loo_score_pp"])
        if s["chosen_name"] == ch["model"]["name"]:
            for a_, b_ in zip(s["model"]["coef"], ch["model"]["coefficients"]):
                chk.c("chosen coefficients", 1e-9).num(key, a_, b_)
            for a_, b_ in zip(s["model"]["center"], ch["model"]["center"]):
                chk.c("chosen centre", 1e-12).num(key, a_, b_)
            for a_, b_ in zip(s["model"]["scale"], ch["model"]["scale"]):
                chk.c("chosen scale", 1e-12).num(key, a_, b_)
        if s["gap"] < 1e-6:
            chk.notes.append("%s: best and second-best LOO scores within %.1e (tie-break decided)" % (key, s["gap"]))
        if 0 <= s["margin_vs_fallback"] < 1e-6:
            chk.notes.append("%s: best candidate vs fallback margin %.1e" % (key, s["margin_vs_fallback"]))
        # disagree_frac alone and starter model, fitted the same way (comparison models)
        if fv.get("disagree_frac_alone"):
            dm = rg.fit([[fnum(r["disagree_frac"])] for r in s["cal"]], s["y"])
            for a_, b_ in zip(dm["coef"], fv["disagree_frac_alone"]["model"]["coefficients"]):
                chk.c("disagree_frac-alone coefficients", 1e-9).num(key, a_, b_)
            s["dis_model"] = dm
        if fv.get("starter"):
            Xs = [[fnum(r[f]) for f in STARTER] for r in s["cal"]]
            sm = rg.fit(Xs, s["y"])
            ls, _ = rg.loo(Xs, s["y"])
            chk.c("starter-3 LOO score", 1e-9).num(key, ls, fv["starter"]["loo_score_pp"])
            for a_, b_ in zip(sm["coef"], fv["starter"]["model"]["coefficients"]):
                chk.c("starter-3 coefficients", 1e-9).num(key, a_, b_)
            s["starter_model"] = sm
    # ---- apply to held-out rows
    for r in ho_rows:
        s = sel[(r["fold"], r["state"])]
        key = "seed %s %s %s %s" % (r["seed"], r["fold"], r["state"], r["roi"])
        chk.c("heldout chosen_model").eq(key, s["chosen_name"], r["chosen_model"])
        p = model_predict(rg, s["chosen_feats"], s["model"], r)
        chk.c("heldout predicted_error_chosen_pp", 1e-9).num(key, p, r["predicted_error_chosen_pp"])
        chk.c("heldout accept_chosen").eq(key, p <= TOL_PP, fbool(r["accept_chosen"]))
        p0 = float(s["m0"][2])
        chk.c("heldout predicted_error_m0_pp", 1e-9).num(key, p0, r["predicted_error_m0_pp"])
        chk.c("heldout accept_m0").eq(key, p0 <= TOL_PP, fbool(r["accept_m0"]))
        if "dis_model" in s and r.get("predicted_error_disagree_frac_pp") not in (None, ""):
            pd_ = float(rg.predict(s["dis_model"], [[fnum(r["disagree_frac"])]])[0])
            chk.c("heldout predicted_error_disagree_frac_pp", 1e-9).num(key, pd_, r["predicted_error_disagree_frac_pp"])
            chk.c("heldout accept_disagree_frac").eq(key, pd_ <= TOL_PP, fbool(r["accept_disagree_frac"]))
        if "starter_model" in s and r.get("predicted_error_starter_pp") not in (None, ""):
            ps = float(rg.predict(s["starter_model"], [[fnum(r[f]) for f in STARTER]])[0])
            chk.c("heldout predicted_error_starter_pp", 1e-9).num(key, ps, r["predicted_error_starter_pp"])
            chk.c("heldout accept_starter").eq(key, ps <= TOL_PP, fbool(r["accept_starter"]))
    return chk, sel, rg


# ----------------------------------------------------------------------------------------------------------------
# check 3: stop rule
# ----------------------------------------------------------------------------------------------------------------
def walk(arm, level, order, H, seed, fold):
    """arm: list of views; order: rois in processing order; H[(seed, fold, state, roi)] -> heldout row."""
    share = LEVEL_SHARE[level]
    cap = 0 if share is None else int(round(share * len(order)))
    cap_total = cap
    out = {}
    for roi in order:
        k = 0
        steps = []
        cap_seen = cap_total   # decision_log's high_cap column is the fold's cap, not the remainder
        while True:
            state = "+".join(arm[:k + 1])
            h = H[(seed, fold, state, roi)]
            pred = fnum(h["predicted_error_chosen_pp"])
            if pred <= TOL_PP:
                steps.append((state, "accept"))
                acc = True
                break
            if k + 1 >= len(arm) or share is None:
                steps.append((state, "abstain"))
                acc = False
                break
            nxt = arm[k + 1]
            if nxt.endswith("_high"):
                if cap > 0:
                    cap -= 1
                    steps.append((state, "request " + nxt))
                    k += 1
                    continue
                steps.append((state, "abstain"))
                acc = False
                break
            steps.append((state, "request " + nxt))
            k += 1
        out[roi] = {"final_state": state, "stage": k + 1, "accepted": acc, "views": arm[:k + 1],
                    "estimate": fnum(h["estimate"]), "predicted_error_pp": pred, "mode": h["mode"],
                    "error_pp": fnum(h["error_pp"]), "signed_error_pp": fnum(h["signed_error_pp"]),
                    "reference_fraction": fnum(h["reference_fraction"]), "steps": steps, "high_cap": cap_seen}
    return out


def view_cost(index_reg, v, npix):
    return npix * index_reg["views"][v]["dwell_s"] * 1e6


def check3(arm_dirs, ho_rows, index, st, training_means):
    chk = Check("CHECK 3  stop-rule decisions recomputed from heldout.csv; compared with policy_results.csv")
    H = {(r["seed"], r["fold"], r["state"], r["roi"]): r for r in ho_rows}
    ireg = {r["roi"]: r for r in index["regions"]}
    order_index = [r["roi"] for r in index["regions"]]
    walks = {}
    for arm_name, d in arm_dirs.items():
        summ = read_json(os.path.join(d, "summary.json"))
        arm = summ.get("arm")
        pol = read_csv(os.path.join(d, "policy_results.csv"))
        log = read_csv(os.path.join(d, "decision_log.csv"))
        # level definitions in the file vs the written ones (caps per fold of n regions: 0, 0, n/4, n/2, n)
        for lv, ldef in summ.get("levels", {}).items():
            share = LEVEL_SHARE.get(lv, "unknown")
            exp_low = share is not None
            chk.c("level definition low_dwell_extras").eq((arm_name, lv), bool(ldef.get("low_dwell_extras")), exp_low)
            for fold, cap in ldef.get("high_cap_per_fold", {}).items():
                n_fold = sum(1 for x in index["regions"] if "outer_" + x["specimen"] == fold)
                chk.c("level definition high cap").eq((arm_name, lv, fold), cap,
                                                     0 if share is None else int(round(share * n_fold)))
        seeds = sorted({r["seed"] for r in pol}, key=int)
        levels = sorted({r["level"] for r in pol if r["policy"].startswith("ours@")},
                        key=lambda s: list(LEVEL_SHARE).index(s))
        for seed in seeds:
            for lv in levels:
                prow = [r for r in pol if r["seed"] == seed and r["policy"] == "ours@" + lv]
                for fold in sorted({r["fold"] for r in prow}):
                    fr = sorted([r for r in prow if r["fold"] == fold], key=lambda r: int(r["position"]))
                    order = [r["roi"] for r in fr]
                    chk.c("fold order = index.json order").eq((arm_name, seed, lv, fold), order,
                                                             [x for x in order_index if x in order])
                    w = walk(arm, lv, order, H, seed, fold)
                    walks[(arm_name, seed, lv, fold)] = w
                    for r in fr:
                        m = w[r["roi"]]
                        key = "%s seed %s %s %s" % (arm_name, seed, lv, r["roi"])
                        okrow = True
                        okrow &= chk.c("final_state").eq(key, m["final_state"], r["final_state"])
                        okrow &= chk.c("stage").eq(key, m["stage"], int(r["stage"]))
                        okrow &= chk.c("accepted").eq(key, m["accepted"], fbool(r["accepted"]))
                        okrow &= chk.c("views_acquired").eq(key, ";".join(m["views"]), r["views_acquired"])
                        okrow &= chk.c("mode").eq(key, m["mode"], r["mode"])
                        okrow &= chk.c("estimate", 1e-12).num(key, m["estimate"], r["estimate"])
                        okrow &= chk.c("predicted_error_pp", 1e-12).num(key, m["predicted_error_pp"], r["predicted_error_pp"])
                        okrow &= chk.c("error_pp", 1e-12).num(key, m["error_pp"], r["error_pp"])
                        npix = 1024 * 1024
                        cbl = view_cost(ireg[r["roi"]], "bse_low", npix)
                        cch = sum(view_cost(ireg[r["roi"]], v, npix) for v in m["views"])
                        cse = sum(view_cost(ireg[r["roi"]], v, npix) for v in m["views"] if not v.startswith("se"))
                        chk.c("cost_bse_low (pixels x dwell)", 1e-6).num(key, cbl, r["cost_bse_low"])
                        chk.c("cost_charged (sum of views)", 1e-6).num(key, cch, r["cost_charged"])
                        chk.c("cost_se_free (SE views free)", 1e-6).num(key, cse, r["cost_se_free"])
                    # decision log, step by step
                    for roi in order:
                        lg = sorted([x for x in log if x["seed"] == seed and x["level"] == lv and x["roi"] == roi],
                                    key=lambda x: int(x["step"]))
                        key = "%s seed %s %s %s" % (arm_name, seed, lv, roi)
                        chk.c("decision_log steps").eq(key, w[roi]["steps"], [(x["state"], x["decision"]) for x in lg])
                        if lg:
                            chk.c("decision_log high_cap").eq(key, w[roi]["high_cap"], int(lg[0]["high_cap"]))
        # control policies: estimates against heldout.csv and own numbers
        full = "+".join(arm)
        ctl_state = {"always_low": "bse_low", "always_bse_se_low": "bse_low+se_low", "always_high": "bse_low+bse_high",
                     "always_all": full}
        for r in pol:
            if r["policy"].startswith("ours@"):
                continue
            key = "%s seed %s %s %s" % (arm_name, r["seed"], r["policy"], r["roi"])
            if r["policy"] in ctl_state:
                h = H[(r["seed"], r["fold"], ctl_state[r["policy"]], r["roi"])]
                chk.c("control estimate (heldout.csv)", 1e-12).num(key, fnum(h["estimate"]), r["estimate"])
                chk.c("control error_pp (heldout.csv)", 1e-12).num(key, fnum(h["error_pp"]), r["error_pp"])
            elif r["policy"] == "always_se_low":
                f = st.get("se_low_fraction_outer", {}).get((r["seed"], r["roi"]))
                if f is not None:
                    chk.c("always_se_low estimate (map)", EXACT).num(key, f, r["estimate"])
            elif r["policy"] == "training_mean":
                chk.c("training_mean estimate (labels)", 1e-12).num(key, training_means[r["fold"]], r["estimate"])
            ref = fnum(r["reference_fraction"])
            chk.c("control error = |estimate - reference|", 1e-9).num(key, abs(fnum(r["estimate"]) - ref) * 100,
                                                                     r["error_pp"])
        st.setdefault("policy_rows", {})[arm_name] = pol
        st.setdefault("e4_summary", {})[arm_name] = summ
        st.setdefault("e4_dir", {})[arm_name] = d
        st.setdefault("arm", {})[arm_name] = arm
    st["walks"] = walks
    return chk


# ----------------------------------------------------------------------------------------------------------------
# check 4: summary numbers
# ----------------------------------------------------------------------------------------------------------------
def spec_mean(rows, val):
    by = {}
    for r in rows:
        by.setdefault(r["specimen"], []).append(val(r))
    per = {s: float(np.mean(v)) for s, v in by.items() if v}
    return (float(np.mean(list(per.values()))) if per else None), per


def policy_stats(rows, with_pred=True):
    n = len(rows)
    acc = [r for r in rows if fbool(r["accepted"])]
    wrong = [r for r in acc if fnum(r["error_pp"]) > TOL_PP]
    forced, _ = spec_mean(rows, lambda r: fnum(r["error_pp"]))
    acc_err, _ = spec_mean(acc, lambda r: fnum(r["error_pp"]))
    return {"n_regions": n, "n_accepted": len(acc), "coverage": len(acc) / n if n else None,
            "wrong_accepts": len(wrong),
            "wrong_accept_list": [{"roi": r["roi"], "signed_error_pp": fnum(r["signed_error_pp"]),
                                   "predicted_error_pp": fnum(r["predicted_error_pp"]) if with_pred else None,
                                   "final_state": r["final_state"]} for r in wrong],
            "forced_answer_error_pp": forced, "accepted_only_error_pp": acc_err,
            "high_dwell_views": sum(1 for r in rows if any(v.endswith("_high") for v in r["views_acquired"].split(";"))),
            "raw_beam_ratio": sum(fnum(r["cost_charged"]) for r in rows) / sum(fnum(r["cost_bse_low"]) for r in rows),
            "wrong_stops_error_gt_5": sum(1 for r in rows if fnum(r["error_pp"]) > TOL_PP)}


def parse_table3(path):
    out = {"seed": None, "rows": {}}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        txt = fh.read()
    m = re.search(r"Outer seed (\d+)", txt)
    if m:
        out["seed"] = m.group(1)

    def first_float(s):
        mm = re.search(r"-?\d+(\.\d+)?", s)
        return float(mm.group(0)) if mm else None

    for line in txt.splitlines():
        if line.startswith("| B. "):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            name = cells[0][3:].strip()
            if "," in name or "random" in name:
                continue
            out["rows"][name] = {"coverage": first_float(cells[1]), "mae_all_pp": first_float(cells[2]),
                                 "mae_accepted_pp": first_float(cells[3]), "wrong_stop_fraction_of_all": first_float(cells[4])}
    return out


def check4(st, sel, e3_summary, ho_rows, inner_seed, out_path):
    chk = Check("CHECK 4  summary numbers recomputed (own aggregation) vs summary.json / table3.md")
    summary = {"e3_dir": st["e3_dir"], "e4_dirs": st["e4_dir"], "inner_seed": inner_seed,
               "outer_seeds": [], "chosen_models": {}, "per_seed": {}}
    for (fold, sname), s in sorted(sel.items()):
        summary["chosen_models"].setdefault(fold, {})[sname] = s["chosen_name"]
    seeds = sorted({r["seed"] for r in ho_rows}, key=int)
    summary["outer_seeds"] = [int(s) for s in seeds]
    for arm_name, t3 in st["table3"].items():
        if t3["seed"] is None:
            chk.notes.append("%s: table3.md missing or without an 'Outer seed N' line; not compared" % arm_name)
        elif t3["seed"] not in seeds:
            chk.notes.append("%s: table3.md is for outer seed %s, not among %s; not compared" % (arm_name, t3["seed"], seeds))
        else:
            chk.notes.append("%s: table3.md rows compared for outer seed %s (%d policies)" % (arm_name, t3["seed"],
                                                                                         len(t3["rows"])))
    for seed in seeds:
        ps = {"stage1_2x2": {}, "arms": {}, "controls": {}, "state_2x2": {}}
        for sname in sorted({r["state"] for r in ho_rows}, key=lambda s: (s.count("+"), s)):
            st1 = [r for r in ho_rows if r["seed"] == seed and r["state"] == sname]
            for mname, col in (("chosen", "predicted_error_chosen_pp"), ("m0", "predicted_error_m0_pp")):
                t = {"accepted_within": 0, "accepted_outside": 0, "rejected_within": 0, "rejected_outside": 0}
                for r in st1:
                    a = fnum(r[col]) <= TOL_PP
                    w = fnum(r["error_pp"]) <= TOL_PP
                    t[("accepted_" if a else "rejected_") + ("within" if w else "outside")] += 1
                ps["state_2x2"].setdefault(sname, {})[mname] = t
                if sname == "bse_low":
                    ps["stage1_2x2"][mname] = t
                fs = e3_summary.get("per_seed", {}).get(seed, {}).get(sname, {}).get(mname)
                if fs:
                    for k, v in t.items():
                        chk.c("E3 summary.json 2x2 (all states)", 0).num("seed %s %s %s %s" % (seed, sname, mname, k),
                                                                         v, fs.get(k))
        for arm_name, pol in st["policy_rows"].items():
            summ = st["e4_summary"][arm_name]
            fsd = summ.get("per_seed", {}).get(seed, {})
            t3 = st["table3"][arm_name]
            ps["arms"][arm_name] = {}
            policies = []
            for r in pol:
                if r["policy"] not in policies:
                    policies.append(r["policy"])
            ps["controls"][arm_name] = {}
            for p in policies:
                rows = [r for r in pol if r["seed"] == seed and r["policy"] == p]
                if not rows:
                    continue
                s_ = policy_stats(rows, with_pred=p.startswith("ours@"))
                if p.startswith("ours@"):
                    ps["arms"][arm_name][p[5:]] = s_
                else:
                    ps["controls"][arm_name][p] = {k: s_[k] for k in ("forced_answer_error_pp", "raw_beam_ratio",
                                                                      "wrong_stops_error_gt_5", "coverage")}
                f = fsd.get(p)
                key = "%s seed %s %s" % (arm_name, seed, p)
                if f:
                    chk.c("summary.json mae_all_pp (forced)", 0.005).num(key, s_["forced_answer_error_pp"], f.get("mae_all_pp"))
                    chk.c("summary.json coverage", 0.005).num(key, s_["coverage"], f.get("coverage"))
                    chk.c("summary.json mae_accepted_pp", 0.005).num(key, s_["accepted_only_error_pp"], f.get("mae_accepted_pp"))
                    chk.c("summary.json n_accepted", 0).num(key, s_["n_accepted"], f.get("n_accepted"))
                    chk.c("summary.json wrong-stop share of all", 1e-9).num(
                        key, s_["wrong_accepts"] / s_["n_regions"], f.get("wrong_stop_fraction_of_all"))
                    if fsd.get("always_low", {}).get("cost_charged"):
                        chk.c("summary.json raw beam ratio", 1e-9).num(
                            key, s_["raw_beam_ratio"], f["cost_charged"] / fsd["always_low"]["cost_charged"])
                if t3["seed"] == seed and p in t3["rows"]:
                    tr = t3["rows"][p]
                    chk.c("table3.md coverage", 0.005 + 1e-9).num(key, s_["coverage"], tr["coverage"])
                    chk.c("table3.md MAE all (forced)", 0.005 + 1e-9).num(key, s_["forced_answer_error_pp"], tr["mae_all_pp"])
                    chk.c("table3.md MAE accepted", 0.005 + 1e-9).num(key, s_["accepted_only_error_pp"], tr["mae_accepted_pp"])
        # controls identical across the two arm folders where they should be
        arms = list(st["policy_rows"])
        if len(arms) == 2:
            for p in ("always_low", "always_bse_se_low", "always_high", "always_se_low", "training_mean"):
                a0 = ps["controls"][arms[0]].get(p)
                a1 = ps["controls"][arms[1]].get(p)
                if a0 and a1:
                    chk.c("control identical in both E4 folders", 1e-12).num(
                        "seed %s %s" % (seed, p), a0["forced_answer_error_pp"], a1["forced_answer_error_pp"])
        summary["per_seed"][seed] = ps
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=1)
    chk.notes.append("summary written to " + out_path)
    return chk, summary


def print_summary(summary, arm_label):
    print()
    print("=" * 110)
    print("SUMMARY (own aggregation: regions within a specimen, then specimens; inner seed %s)" % summary["inner_seed"])
    print("arms: prereg = bse_low -> se_low -> bse_high -> abstain; BSE-only = bse_low -> bse_high -> abstain. "
          "wrong = accepted with error > 5 pp; coverage = accepted/n; forced = all regions at the final state; "
          "high = regions given bse_high; beam x = sum(cost_charged)/sum(cost_bse_low)")
    print("Chosen risk models:")
    for fold, d in summary["chosen_models"].items():
        print("  %-18s " % fold + "  ".join("%s: %s" % (k, v) for k, v in d.items()))
    for seed, ps in summary["per_seed"].items():
        print("-" * 110)
        print("outer seed %s" % seed)
        for m, t in ps["stage1_2x2"].items():
            print("  stage 1 (bse_low) %-6s accept&within %2d  accept&outside %2d  reject&within %2d  reject&outside %2d"
                  % (m, t["accepted_within"], t["accepted_outside"], t["rejected_within"], t["rejected_outside"]))
        print("  %-9s %-5s %6s %8s %9s %9s %5s %8s" % ("arm", "level", "wrong", "coverage", "forced pp", "acc. pp",
                                                      "high", "beam x"))
        for arm_name, lv in ps["arms"].items():
            for level in ("B100", "B0"):
                s = lv.get(level)
                if not s:
                    continue
                print("  %-9s %-5s %6d %8.2f %9.2f %9s %5d %8.2f" % (
                    arm_label.get(arm_name, arm_name), level, s["wrong_accepts"], s["coverage"],
                    s["forced_answer_error_pp"],
                    "%.2f" % s["accepted_only_error_pp"] if s["accepted_only_error_pp"] is not None else "n/a",
                    s["high_dwell_views"], s["raw_beam_ratio"]))
                for w in s["wrong_accept_list"]:
                    print("      wrong accept: %-28s signed error %+7.2f pp  predicted %5.2f pp  at %s" % (
                        w["roi"], w["signed_error_pp"], w["predicted_error_pp"], w["final_state"]))
        print("  controls  %-26s %9s %8s %12s" % ("policy", "forced pp", "beam x", "error>5 pp"))
        seen = set()
        for arm_name, ctl in ps["controls"].items():
            for p, s in ctl.items():
                tag = p if p != "always_all" else "always_all (%s)" % arm_label.get(arm_name, arm_name)
                if tag in seen:
                    continue
                seen.add(tag)
                print("            %-26s %9.2f %8.2f %12s" % (tag, s["forced_answer_error_pp"], s["raw_beam_ratio"],
                                                          s["wrong_stops_error_gt_5"] if p.startswith("always") else "-"))


# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e3", required=True)
    ap.add_argument("--e4", required=True, help="E4 folder, preregistered arm bse_low -> se_low -> bse_high")
    ap.add_argument("--e4-bse", required=True, dest="e4_bse", help="E4 folder, BSE-only arm bse_low -> bse_high")
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache-root", required=True, dest="cache_root")
    ap.add_argument("--summary-dir", default="results/verify", dest="summary_dir",
                    help="folder for the recomputed summary_<e3 folder>.json")
    ap.add_argument("--sample", type=int, default=None,
                    help="check 1 only: process N (model, region) map groups per table, evenly spaced (default all)")
    args = ap.parse_args()
    t0 = time.time()

    risk = read_json(os.path.join(args.e3, "risk_models.json"))
    e3_summary = read_json(os.path.join(args.e3, "summary.json"))
    cal_rows = read_csv(os.path.join(args.e3, "calibration.csv"))
    ho_rows = read_csv(os.path.join(args.e3, "heldout.csv"))
    index = read_json(os.path.join(args.data, "index.json"))
    idx_specimen = {r["roi"]: r["specimen"] for r in index["regions"]}

    inner_seed = risk.get("inner_seed")
    seeds_files = sorted({int(r["seed"]) for r in ho_rows})
    print("verify_e3_e4.py  e3=%s  e4=%s  e4-bse=%s" % (args.e3, args.e4, args.e4_bse))
    print("inner seed (risk_models.json) = %s; e3 summary.json inner_seed = %s; outer seeds in heldout.csv = %s; "
          "summary seeds_evaluated = %s" % (inner_seed, e3_summary.get("inner_seed"), seeds_files,
                                            e3_summary.get("seeds_evaluated")))
    pre = Check("CHECK 0  run metadata consistency")
    pre.c("inner seed risk_models vs summary").eq("e3", inner_seed, e3_summary.get("inner_seed"))
    pre.c("outer seeds heldout.csv vs summary").eq("e3", seeds_files, sorted(e3_summary.get("seeds_evaluated", [])))
    pre.c("tolerance_pp").eq("risk_models", float(risk.get("tolerance_pp", TOL_PP)), TOL_PP)
    pre.c("threshold").eq("risk_models", float(risk.get("threshold", THR)), THR)
    for name, d in (("e4", args.e4), ("e4-bse", args.e4_bse)):
        s = read_json(os.path.join(d, "summary.json"))
        pre.c("E4 risk-model inner seed").eq(name, s.get("risk_models", {}).get("inner_seed"), inner_seed)
        pre.c("E4 outer seeds").eq(name, sorted(int(x) for x in s.get("seeds_evaluated", [])), seeds_files)
        pol = read_csv(os.path.join(d, "policy_results.csv"))
        pre.c("E4 policy_results seeds").eq(name, sorted({int(r["seed"]) for r in pol}), seeds_files)
        pre.c("E4 tolerance").eq(name, float(s.get("tolerance_pp", TOL_PP)), TOL_PP)
    # file integrity: hashes recorded before scoring, and the frozen risk models used by E4
    import hashlib

    def sha(path):
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()

    for fn, hv in (e3_summary.get("pre_score_sha256") or {}).items():
        pre.c("E3 pre-scoring sha256").eq(fn, sha(os.path.join(args.e3, fn)), hv)
    rm_sha = sha(os.path.join(args.e3, "risk_models.json"))
    for name, d in (("e4", args.e4), ("e4-bse", args.e4_bse)):
        s = read_json(os.path.join(d, "summary.json"))
        pre.c("E4 used this risk_models.json (sha256)").eq(name, s.get("risk_models", {}).get("sha256"), rm_sha)
    hp = os.path.join(args.e3, "heldout_predictions.csv")
    if os.path.exists(hp):
        pred_rows = read_csv(hp)
        hkey = {(r["seed"], r["fold"], r["state"], r["roi"]): r for r in ho_rows}
        pre.c("heldout_predictions rows = heldout rows").eq("e3", sorted(hkey),
                                                            sorted((r["seed"], r["fold"], r["state"], r["roi"])
                                                                   for r in pred_rows))
        for r in pred_rows:
            h = hkey.get((r["seed"], r["fold"], r["state"], r["roi"]))
            if h is not None:
                pre.c("heldout_predictions = heldout.csv (shared cols)").eq(
                    (r["seed"], r["state"], r["roi"]), {k: v for k, v in r.items()}, {k: h.get(k) for k in r})
    arm_pre = read_json(os.path.join(args.e4, "summary.json")).get("arm")
    arm_bse = read_json(os.path.join(args.e4_bse, "summary.json")).get("arm")
    pre.c("arm of --e4").eq("e4", arm_pre, ["bse_low", "se_low", "bse_high"])
    pre.c("arm of --e4-bse").eq("e4-bse", arm_bse, ["bse_low", "bse_high"])
    pre.report()

    # reference fractions from the labels, one label at a time
    refs = {}
    for r in index["regions"]:
        y = np.load(os.path.join(args.data, "labels", r["roi"] + ".npy"))
        refs[r["roi"]] = int(np.count_nonzero(y)) / y.size
        del y
    training_means = {}
    for fold, fv in risk["folds"].items():
        tr = [roi for roi, s in idx_specimen.items() if s != fv["held_out_specimen"]]
        training_means[fold] = float(np.mean([refs[x] for x in tr]))

    st = {"e3_dir": args.e3}
    print()
    print("Conventions used for check 1 (the written description leaves these open):")
    for c in CONVENTIONS:
        print("  - " + c)
    c1 = check1(args, cal_rows, ho_rows, inner_seed, index, refs, st)
    c1.report()
    print()
    c2, sel, rg = check2(cal_rows, ho_rows, risk, idx_specimen)
    c2.report()
    print()
    arm_dirs = {"bse_low>se_low>bse_high": args.e4, "bse_low>bse_high": args.e4_bse}
    c3 = check3(arm_dirs, ho_rows, index, st, training_means)
    c3.report()
    print()
    st["table3"] = {k: parse_table3(os.path.join(d, "table3.md")) for k, d in arm_dirs.items()}
    os.makedirs(args.summary_dir, exist_ok=True)
    out_path = os.path.join(args.summary_dir,
                            "summary_%s.json" % os.path.basename(os.path.normpath(args.e3)))
    c4, summary = check4(st, sel, e3_summary, ho_rows, inner_seed, out_path)
    c4.report()
    print_summary(summary, {"bse_low>se_low>bse_high": "prereg", "bse_low>bse_high": "BSE-only"})
    print("=" * 110)
    print("OVERALL: " + ", ".join("check %d %s" % (i, "PASS" if c.ok else "FAIL")
                                  for i, c in enumerate([pre, c1, c2, c3, c4])))
    print("runtime %.1f s; peak working set %.0f MB" % (time.time() - t0, peak_memory_mb()))
    return 0 if all(c.ok for c in (pre, c1, c2, c3, c4)) else 1


if __name__ == "__main__":
    sys.exit(main())
