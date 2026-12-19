"""Recovery of rejected positions (Arm A), plain interpolation (Arm B, control only) and the
artificial-gap test G7f. TRAIN images only. core.py is used, never changed.

Usage: python recover_v1.py [--smoke | --g7d]
Criteria (written before the first run): results/app_recover/criteria_v1.json
"""
import csv
import hashlib
import json
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import app_logic as logic
import core
import separation as sep
import verify_core as vc
from profile_all import CASES, load
from profile_check import END_MARGIN_PX, OUT

SEED = 0
TRAIN = ["11", "17", "26", "28", "38"]
GAP_IMAGES = ["17", "38"]
RES = OUT / "app_recover"
STEP = 25.0

# fixed before the first run (criteria_v1.json)
K, K_MIN_TOTAL = 5, 4
SD_FACTOR, WIN_MIN, WIN_MAX = 2.0, 15.0, 30.0
THRESHOLD = 0.6 * sep.K_SIGMA            # noise sigmas
RUN_LIMIT_NM = 100.0
GAPS_PER_LENGTH, LENGTHS = 20, (1, 2, 3)
ERASE_HALF_NM, FLANK_NM, DONOR_FAR_NM = 200.0, (150.0, 300.0), 500.0
NEAR = 40                                # positions measured on each side of an artificial gap
BLUE, GREEN, ORANGE, INK = "#2a78d6", "#008300", "#eb6834", "#0b0b0b"


def log(msg):
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(RES / "recover_v1.log", "a") as f:
        f.write(line + "\n")


def load_image(n):
    annot, clean = [(a, c) for nm, a, c in CASES if nm == f"TEM {n}"][0]
    mask, img, _, px = load(annot, clean)
    return np.asarray(img, float), mask, px, clean.name


# ------------------------------------------------------------------ positions

def sample_line(img, px, poly):
    """The same positions as core.measure_lines takes on one polyline."""
    path, s_px = core.pixel_path(poly, 1.0)
    s_nm = s_px * px
    arc = np.arange(STEP / 2, s_nm[-1], STEP)
    idx = np.clip(np.searchsorted(s_nm, arc), 0, len(path) - 1)
    r, c = path[idx].T
    m, (H, W) = END_MARGIN_PX, img.shape
    inside = (r >= m) & (r < H - m) & (c >= m) & (c < W - m)
    return dict(path=path, s_nm=s_nm, idx=idx[inside], arc=arc[inside], length=float(s_nm[-1]))


def measure_at(img, px, line, which):
    """Normal-rule measurement at the chosen positions of one line."""
    path, out = line["path"], []
    pts = core.measure_points(img, px, path, line["idx"][which]) if len(which) else []
    for i, m in zip(which, pts):
        j = int(line["idx"][i])
        t = (path[min(j + 15, len(path) - 1)] - path[max(j - 15, 0)])[::-1]        # (x, y)
        # +1 if "+offset" of the oriented profile points to the positive side of the line
        tau = 1.0 if t[0] * m["axis_y"] - t[1] * m["axis_x"] >= 0 else -1.0
        p = dict(arc=float(line["arc"][i]), used=m["reason"] == "", reason=m["reason"], tau=tau,
                 raw=m["raw"], sigma=m["sigma"], row=m["row"], col=m["col"],
                 sep=np.nan, a=np.nan, b=np.nan)
        if p["used"]:
            p["sep"] = m["sep"]
            p["a"], p["b"] = sorted((tau * m["t_left"], tau * m["t_right"]))
        out.append(p)
    return out


# ------------------------------------------------------------------ Arm A

def windowed_search(raw, px, sigma, windows, preds):
    """Rule (b) restricted to one window per side (oriented nm; [0] left, [1] right).
    Returns (dict, "") or (None, why)."""
    G = sep.GRID
    s = ndi.gaussian_filter1d(raw(G), px)
    i0 = int(np.argmin(np.abs(G)))
    i = np.arange(1, len(s) - 1)
    minima = i[(s[i] < s[i - 1]) & (s[i] <= s[i + 1])]
    ks = []
    for (lo, hi), pred, side in zip(windows, preds, ("left", "right")):
        cand = []
        for k in minima[(G[minima] >= lo) & (G[minima] <= hi)]:
            a, b = sorted((k, i0))
            depth = s[a:b + 1].max() - s[k]
            if depth > THRESHOLD * sigma:
                cand.append((depth, int(k)))
        if not cand:
            return None, f"no_min_in_window_{side}"
        best = max(d for d, _ in cand)
        ks.append(min((k for d, k in cand if np.isclose(d, best)), key=lambda k: abs(G[k] - pred)))
    iL, iR = ks
    bmax = s[iL:iR + 1].max()
    mus = []
    for side, k, (lo, hi) in (("left", iL, windows[0]), ("right", iR, windows[1])):
        d = bmax - s[k]
        lev = s[k] + d / 2
        cross = [sep.cross(s, k, lev, +1 if side == "left" else -1),
                 sep.cross(s, k, lev, -1 if side == "left" else +1)]
        hws = [abs(v - G[k]) for v in cross if np.isfinite(v)]
        fit = sep.fit_line(raw, G[k], np.mean(hws) if hws else 2 * px, bmax, px, sigma) \
            if d > 0 else None
        if fit is None:
            return None, f"fit_fail_{side}"
        mu, _, depth, _ = fit
        if depth <= THRESHOLD * sigma:
            return None, f"shallow_{side}"
        if not lo <= mu <= hi:
            return None, f"fit_left_window_{side}"
        mus.append(mu)
    if mus[1] - mus[0] <= 0:
        return None, "lines_crossed"
    return dict(t_left=mus[0], t_right=mus[1], sep=mus[1] - mus[0], k=(iL, iR),
                windows=windows), ""


def assert_real_minima(raw, px, found):
    """G7c: both lines sit on a local intensity minimum inside their search window."""
    G = sep.GRID
    s = ndi.gaussian_filter1d(raw(G), px)
    for k, (lo, hi) in zip(found["k"], found["windows"]):
        assert s[k] < s[k - 1] and s[k] <= s[k + 1], "G7c: not a local minimum"
        assert lo <= G[k] <= hi, "G7c: minimum outside the window"


def recover(points, i, ok):
    """Try to recover points[i] using the accepted positions flagged in ok.
    Returns (dict with sep, a, b) or (None, why)."""
    before = [j for j in range(i - 1, -1, -1) if ok[j]][:K]
    after = [j for j in range(i + 1, len(points)) if ok[j]][:K]
    if not before or not after or len(before) + len(after) < K_MIN_TOTAL:
        return None, "too_few_neighbours"
    near = before + after
    arc = np.array([points[j]["arc"] for j in near])
    p = points[i]
    geom = {}
    for key, sign in (("a", -1.0), ("b", 1.0)):
        y = np.array([points[j][key] for j in near])
        coef = np.polyfit(arc, y, 1)
        sd = np.sqrt(np.sum((y - np.polyval(coef, arc)) ** 2) / (len(y) - 2))
        pred = float(np.polyval(coef, p["arc"]))
        half = float(np.clip(SD_FACTOR * sd, WIN_MIN, WIN_MAX))
        oriented = sign * p["tau"]                       # which side of the oriented profile
        lo, hi = sorted((p["tau"] * (pred - half), p["tau"] * (pred + half)))
        rlo, rhi = (-sep.SEARCH[1], -sep.SEARCH[0]) if oriented < 0 else sep.SEARCH
        lo, hi = max(lo, rlo), min(hi, rhi)
        if lo > hi:
            return None, "window_outside_search_range"
        geom["left" if oriented < 0 else "right"] = ((lo, hi), p["tau"] * pred)
    windows, preds = zip(geom["left"], geom["right"])
    found, why = windowed_search(p["raw"], p["px"], p["sigma"], windows, preds)
    if found is None:
        return None, why
    assert_real_minima(p["raw"], p["px"], found)
    a, b = sorted((p["tau"] * found["t_left"], p["tau"] * found["t_right"]))
    return dict(sep=found["sep"], a=a, b=b), ""


def with_px(points, px):
    for p in points:
        p["px"] = px
    return points


# ------------------------------------------------------------------ both arms on one image

def run_image(n):
    img, mask, px, clean = load_image(n)
    polys = vc.skeleton_polylines(mask)
    rows, offset = [], 0.0
    for li, poly in enumerate(polys):
        if len(core.pixel_path(poly, 1.0)[0]) < 2:
            continue
        line = sample_line(img, px, poly)
        pts = with_px(measure_at(img, px, line, np.arange(len(line["idx"]))), px)
        ok = np.array([p["used"] for p in pts], bool)
        for p in pts:
            p.update(line=li, global_arc=offset + p["arc"], status="accepted" if p["used"] else
                     "rejected", run_nm=0.0, sep_a=p["sep"], sep_b=p["sep"])
        offset += line["length"]
        runs = logic.rejected_runs(~ok, np.zeros(len(pts)), np.array([p["arc"] for p in pts]),
                                   STEP) if len(pts) else []
        for run in runs:
            span = len(run) * STEP
            for i in run:
                pts[i]["run_nm"] = span
                if span >= RUN_LIMIT_NM:
                    pts[i]["reason"] += ";run_too_long"
                    continue
                got, why = recover(pts, i, ok)
                if got is None:
                    pts[i]["reason"] += ";" + why
                else:
                    pts[i].update(status="recovered", sep_a=got["sep"], a=got["a"], b=got["b"])
                before = [j for j in range(i - 1, -1, -1) if ok[j]][:1]
                after = [j for j in range(i + 1, len(pts)) if ok[j]][:1]
                if before and after:
                    q = [pts[before[0]], pts[after[0]]]
                    pts[i]["sep_b"] = float(np.interp(pts[i]["arc"], [x["arc"] for x in q],
                                                      [x["sep"] for x in q]))
        rows += pts

    # the positions and the accepted values must be those of the app itself
    r = core.measure_lines(img, px, polys)
    acc = np.array([p["sep"] for p in rows if p["used"]])
    assert len(rows) == len(r["used"]) and len(acc) == r["n_used"]
    assert abs(np.median(acc) - r["median_sep_nm"]) < 1e-9
    gaps = logic.gap_runs(r)
    return dict(image=n, px=px, file=clean, img=img, rows=rows, n_gaps=len(gaps),
                gap_nm=sum(len(g) for g in gaps) * STEP)


def iqr(v):
    q = np.percentile(v, [25, 75])
    return float(q[1] - q[0])


def summary(res):
    rows, total = res["rows"], len(res["rows"])
    acc = np.array([p["sep"] for p in rows if p["used"]])
    a = np.r_[acc, [p["sep_a"] for p in rows if p["status"] == "recovered"]]
    b = np.array([p["sep_b"] for p in rows if np.isfinite(p["sep_b"])])
    n_rec = len(a) - len(acc)
    d = dict(image=f"TEM {res['image']}", px_nm=round(res["px"], 4), n_positions=total,
             n_accepted=len(acc), n_recovered=n_rec, n_rejected=total - len(a),
             reject_frac_before=1 - len(acc) / total, reject_frac_after=1 - len(a) / total,
             median_accepted=float(np.median(acc)), median_with_recovered=float(np.median(a)),
             delta_median=float(np.median(a) - np.median(acc)), iqr_accepted=iqr(acc),
             iqr_with_recovered=iqr(a), iqr_change_pct=100 * (iqr(a) / iqr(acc) - 1),
             armb_n_filled=len(b) - len(acc), armb_reject_frac_after=1 - len(b) / total,
             armb_median=float(np.median(b)), armb_delta_median=float(np.median(b) - np.median(acc)),
             armb_iqr=iqr(b), armb_iqr_change_pct=100 * (iqr(b) / iqr(acc) - 1),
             gap_runs_100nm=res["n_gaps"], gap_length_nm=res["gap_nm"])
    return d


def write_positions(res):
    with open(RES / f"recover_v1_TEM{res['image']}.csv", "w", newline="") as f:
        f.write(f"# TEM {res['image']}, {res['file']}, {res['px']:.4f} nm/px (NeXus axis); "
                f"expert-mask skeleton; {date.today().isoformat()}; seed {SEED}\n"
                "# inner/outer are names only: the lines on the negative and positive side of the "
                "traced line. arc_nm runs on from one segment (column line) to the next.\n"
                "# sep_nm: empty if rejected. arm_b_sep_nm: interpolation control, not a "
                "measurement.\n")
        w = csv.writer(f)
        w.writerow(["line", "arc_nm", "status", "sep_nm", "inner_offset_nm", "outer_offset_nm",
                    "run_length_nm", "reason", "arm_b_sep_nm"])
        num = lambda v: f"{v:.2f}" if np.isfinite(v) else ""
        for p in res["rows"]:
            have = p["status"] != "rejected"
            w.writerow([p["line"], f"{p['global_arc']:.1f}", p["status"],
                        num(p["sep_a"]) if have else "", num(p["a"]) if have else "",
                        num(p["b"]) if have else "", f"{p['run_nm']:.0f}", p["reason"],
                        num(p["sep_b"])])


# ------------------------------------------------------------------ G7f artificial gaps

def erase(img, px, line, i0, length, far, rng):
    """Replace the membrane over positions i0..i0+length-1 by texture from elsewhere in the
    same image. Returns (rows, cols, old values) so the image can be restored."""
    path, s_nm = line["path"].astype(float), line["s_nm"]
    a0, a1 = line["arc"][i0], line["arc"][i0 + length - 1]
    tree = cKDTree(path)
    sel = path[(s_nm >= a0 - 100) & (s_nm <= a1 + 100)]
    pad = int(FLANK_NM[1] / px) + 1
    H, W = img.shape
    r0, r1 = max(int(sel[:, 0].min()) - pad, 0), min(int(sel[:, 0].max()) + pad + 1, H)
    c0, c1 = max(int(sel[:, 1].min()) - pad, 0), min(int(sel[:, 1].max()) + pad + 1, W)
    rr, cc = np.mgrid[r0:r1, c0:c1]
    d, j = tree.query(np.c_[rr.ravel(), cc.ravel()])
    d, s, rr, cc = d * px, s_nm[j], rr.ravel(), cc.ravel()
    band = (d <= ERASE_HALF_NM) & (s >= a0 - STEP / 2) & (s <= a1 + STEP / 2)
    flank = (d >= FLANK_NM[0]) & (d <= FLANK_NM[1]) & (s >= a0 - 100) & (s <= a1 + 100)
    ref = img[rr[flank], cc[flank]]
    med, sd = np.median(ref), ref.std()
    br, bc = rr[band], cc[band]
    h, w = br.max() - br.min() + 1, bc.max() - bc.min() + 1
    dr, dc = br - br.min(), bc - bc.min()
    cands = []
    for _ in range(100000):
        y, x = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
        if not far[y:y + h, x:x + w].all():
            continue
        v = img[y + dr, x + dc]
        cands.append((abs(np.median(v) - med) / sd + abs(v.std() - sd) / sd, int(y), int(x)))
        if len(cands) == 300:
            break
    assert cands, "no donor region far enough from the annotation"
    cands.sort()
    _, y, x = cands[rng.integers(0, min(10, len(cands)))]
    old = img[br, bc].copy()
    donor = img[y + dr, x + dc]
    img[br, bc] = np.clip(donor - np.median(donor) + med, 0, 255)
    return br, bc, old


def gap_test(n, per_length=GAPS_PER_LENGTH):
    img, mask, px, _ = load_image(n)
    rng = np.random.default_rng(SEED)
    far = ndi.distance_transform_edt(~mask.astype(bool)) * px > DONOR_FAR_NM
    lines, flags = [], []
    for poly in vc.skeleton_polylines(mask):
        if len(core.pixel_path(poly, 1.0)[0]) < 2:
            continue
        line = sample_line(img, px, poly)
        lines.append(line)
        flags.append(np.array([p["used"] for p in
                               measure_at(img, px, line, np.arange(len(line["idx"])))], bool))
    taken, gaps = set(), []
    for length in LENGTHS:
        starts = []
        for li, (line, ok) in enumerate(zip(lines, flags)):
            for i in range(1, len(ok) - length):
                block = slice(i - 1, i + length + 1)
                if (ok[block].all() and np.all(np.diff(line["arc"][block]) <= 1.5 * STEP)
                        and ok.sum() - length >= K_MIN_TOTAL and (li, i) not in taken):
                    starts.append((li, i))
        pick = rng.choice(len(starts), size=min(per_length, len(starts)), replace=False)
        assert len(pick) == per_length, f"only {len(starts)} places for gaps of {length}"
        for k in pick:
            taken.add(starts[k])
            gaps.append((length,) + starts[k])

    out, example = [], None
    for length, li, i0 in gaps:
        line = lines[li]
        lo, hi = max(i0 - NEAR, 0), min(i0 + length + NEAR, len(line["idx"]))
        which, gap = np.arange(lo, hi), list(range(i0 - lo, i0 - lo + length))

        def forced_search(pts):
            ok = np.array([p["used"] for p in pts], bool)
            ok[gap] = False
            return [recover(pts, i, ok)[0] is not None for i in gap]

        before = forced_search(with_px(measure_at(img, px, line, which), px))
        clean = img.copy() if example is None and length == 3 else None
        br, bc, old = erase(img, px, line, i0, length, far, rng)
        pts = with_px(measure_at(img, px, line, which), px)
        forced = forced_search(pts)
        ok = np.array([p["used"] for p in pts], bool)
        runs = logic.rejected_runs(~ok, np.zeros(len(pts)), np.array([p["arc"] for p in pts]),
                                   STEP)
        short = {i for run in runs if len(run) * STEP < RUN_LIMIT_NM for i in run}
        pipeline = [i in short and recover(pts, i, ok)[0] is not None for i in gap]
        if clean is not None:
            example = dict(before=clean, after=img.copy(), px=px, forced=forced,
                           xy=np.array([[pts[i]["col"], pts[i]["row"]] for i in gap]))
        img[br, bc] = old
        out.append(dict(image=f"TEM {n}", gap_positions=length, line=li, start=int(i0),
                        forced_recovered=int(sum(forced)), pipeline_recovered=int(sum(pipeline)),
                        normal_rule_accepts=int(ok[gap].sum()),
                        found_before_erasing=int(sum(before))))
    return out, example


def fractions(gaps):
    n = sum(g["gap_positions"] for g in gaps)
    return dict(n_gaps=len(gaps), n_positions=n,
                **{k: sum(g[k] for g in gaps) / n for k in
                   ("forced_recovered", "pipeline_recovered", "normal_rule_accepts",
                    "found_before_erasing")})


# ------------------------------------------------------------------ figures

def figure_recovery(results, sums):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.5), facecolor="#fcfcfb")
    for ax, res, s in zip(axes.flat, results, sums):
        ax.imshow(res["img"], cmap="gray", alpha=0.45, interpolation="antialiased")
        for status, colour, size in (("accepted", BLUE, 3), ("recovered", GREEN, 9),
                                     ("rejected", ORANGE, 6)):
            xy = np.array([[p["col"], p["row"]] for p in res["rows"] if p["status"] == status])
            if len(xy):
                ax.scatter(*xy.T, s=size, c=colour, linewidths=0, label=status)
        ax.set_title(f"{s['image']} ({s['px_nm']:.2f} nm/px): not measured "
                     f"{100 * s['reject_frac_before']:.0f}% → {100 * s['reject_frac_after']:.0f}%, "
                     f"{s['n_recovered']} recovered", fontsize=10)
        ax.set_axis_off()
        ins = ax.inset_axes([0.70, 0.64, 0.29, 0.29])
        vals = [s["median_accepted"], s["median_with_recovered"], s["armb_median"]]
        ins.scatter(range(3), vals, c=[BLUE, GREEN, INK], s=18)
        for k, v in enumerate(vals):
            ins.text(k, v + 1.6, f"{v:.0f}", ha="center", fontsize=8, color=INK)
        ins.set_xticks(range(3), ["accepted\nonly", "+ A", "+ B"], fontsize=7)
        ins.set_xlim(-0.5, 2.5)
        ins.set_ylim(min(vals) - 8, max(vals) + 10)
        ins.tick_params(axis="y", labelsize=7)
        ins.set_title("median, nm", fontsize=7)
        ins.patch.set_alpha(0.92)
    last = axes.flat[-1]
    last.set_axis_off()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    last.legend(handles, labels, markerscale=3, frameon=False, loc="upper left", fontsize=11)
    last.text(0, 0.55, "Each dot is one position on the expert's line, every 25 nm.\n"
              "accepted: both dark lines found by the normal rule\n"
              "recovered: found again near the neighbours' prediction (Arm A)\n"
              "rejected: not measured\n\n"
              "Inset: median SEPARATION, accepted only / with Arm A /\n"
              "with Arm B (interpolation, control only, no pixel evidence).\n"
              "3.38 and 5.51 nm images are never pooled.", va="top", fontsize=9,
              transform=last.transAxes)
    fig.tight_layout()
    fig.savefig(RES / "figure21_recovery.png", dpi=150)
    plt.close(fig)


def figure_synthetic(tests):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5), facecolor="#fcfcfb")
    for row, (n, (gaps, ex)) in zip(axes, tests.items()):
        cx, cy = ex["xy"].mean(axis=0)
        h = 350 / ex["px"]
        for ax, key, title in ((row[0], "before", "original"), (row[1], "after", "membrane erased")):
            ax.imshow(ex[key], cmap="gray", vmin=0, vmax=255)
            ax.set_xlim(cx - h, cx + h)
            ax.set_ylim(cy + h, cy - h)
            ax.set_axis_off()
            ax.set_title(f"TEM {n} ({ex['px']:.2f} nm/px): {title}", fontsize=10)
        for xy, hit in zip(ex["xy"], ex["forced"]):
            row[1].plot(*xy, "o" if hit else "x", color=GREEN if hit else ORANGE, ms=7)
        ax = row[2]
        keys = (("found_before_erasing", "membrane there", "#2a78d6"),
                ("forced_recovered", "erased, forced search", "#008300"),
                ("pipeline_recovered", "erased, as Arm A runs", "#eb6834"),
                ("normal_rule_accepts", "erased, normal rule accepts", "#52514e"))
        groups = [[g for g in gaps if g["gap_positions"] == L] for L in LENGTHS] + [gaps]
        for k, (key, label, colour) in enumerate(keys):
            v = [100 * fractions(g)[key] for g in groups]
            x = np.arange(4) + (k - 1.5) * 0.21
            ax.bar(x, v, 0.19, color=colour, label=label)
            ax.text(x[-1], v[-1] + 1, f"{v[-1]:.0f}", ha="center", fontsize=8)
        ax.axhline(15, color=INK, lw=1, ls="--")
        ax.text(-0.45, 16.5, "limit for erased: 15%", fontsize=8)
        ax.set_xticks(range(4), ["1", "2", "3", "all"])
        ax.set_xlabel("gap length (positions of 25 nm)")
        ax.set_ylabel("positions 'found' (%)")
        ax.set_ylim(0, 128)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][2].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("G7f: does the search find lines where the membrane was erased? (60 gaps per "
                 "image; circle = 'recovered', cross = refused)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RES / "figure21b_synthetic.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ runs

def smoke():
    img, mask, px, _ = load_image("17")
    poly = max(vc.skeleton_polylines(mask), key=lambda p: core.arc_length(p)[-1])
    line = sample_line(img, px, poly)
    pts = with_px(measure_at(img, px, line, np.arange(min(40, len(line["idx"])))), px)
    ok = np.array([p["used"] for p in pts], bool)
    for i in [j for j in range(5, len(pts) - 5) if ok[j]][:5]:
        got, why = recover(pts, i, np.where(np.arange(len(pts)) == i, False, ok))
        log(f"smoke position {i}: rule sep {pts[i]['sep']:.1f}, search "
            f"{'sep %.1f' % got['sep'] if got else why}")
    gaps, _ = gap_test("17", per_length=1)
    log(f"smoke gaps (3 only): {fractions(gaps)}")


def g7d():
    target = RES / "g7d_rerun"
    target.mkdir(exist_ok=True)
    vc.RES, vc.FIG = target, target / "12_app_core_rerun.png"
    sys.argv = ["verify_core.py"]
    vc.main()

    def rows(p):
        return [x for x in p.read_text().splitlines() if not x.startswith("#")]

    same_csv = rows(target / "verify_core.csv") == rows(OUT / "app_core" / "verify_core.csv")
    core_hash = hashlib.sha256((Path(__file__).parent / "core.py").read_bytes()).hexdigest()[:16]
    # the warning and the overlay must not change anything in a result
    img, mask, px, _ = load_image("28")
    r = core.measure_lines(img, px, vc.skeleton_polylines(mask))
    keys = ("sep_nm", "used", "rejected", "xy", "t_left_nm", "t_right_nm", "median_sep_nm",
            "iqr_nm", "n_used", "n_rejected")
    copy = {k: np.array(r[k], copy=True) for k in keys}
    logic.gap_warning(r)
    logic.overlay(r, 0)
    untouched = all(np.array_equal(copy[k], np.array(r[k]), equal_nan=copy[k].dtype.kind == "f")
                    for k in keys)
    out = dict(G7d_pass=bool(same_csv and untouched and core_hash == "c4853b6a9e0d2418"),
               verify_core_csv_identical=same_csv, warning_changes_nothing=untouched,
               core_sha256_16=core_hash)
    (RES / "g7d_v1.json").write_text(json.dumps(out, indent=1))
    log(f"G7d {out}")


def main():
    np.random.seed(SEED)
    criteria = json.loads((RES / "criteria_v1.json").read_text())
    assert criteria["written_before_running"]
    log(f"start args={sys.argv[1:]} seed={SEED} core={core.VERSION}")
    if "--smoke" in sys.argv:
        smoke()
        log("end smoke")
        return
    if "--g7d" in sys.argv:
        g7d()
        return
    results = []
    for n in TRAIN:
        results.append(run_image(n))
        write_positions(results[-1])
        log(f"TEM {n}: {summary(results[-1])}")
    sums = [summary(r) for r in results]
    figure_recovery(results, sums)

    tests, all_gaps = {}, []
    for n in GAP_IMAGES:
        tests[n] = gap_test(n)
        all_gaps += tests[n][0]
        log(f"G7f TEM {n}: {fractions(tests[n][0])}")
    figure_synthetic(tests)
    with open(RES / "g7f_gaps_v1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_gaps[0]))
        w.writeheader()
        w.writerows(all_gaps)

    frac = {n: fractions(tests[n][0]) for n in GAP_IMAGES}
    for s in sums:
        f = frac.get(s["image"].split()[1])
        for key, col in (("forced_recovered", "g7f_forced_frac"),
                         ("pipeline_recovered", "g7f_pipeline_frac"),
                         ("normal_rule_accepts", "g7f_normal_rule_accepts_frac"),
                         ("found_before_erasing", "g7f_before_erase_frac")):
            s[col] = f[key] if f else ""
    with open(RES / "summary_v1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sums[0]))
        w.writeheader()
        for s in sums:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in s.items()})

    gates = dict(
        G7a=all(s["reject_frac_after"] <= 0.25 for s in sums),
        G7b=all(abs(s["delta_median"]) <= 5 for s in sums),
        G7c=True,                       # asserted for every recovered point, run would stop
        G7e=all(s["iqr_change_pct"] >= -10 for s in sums),
        G7f=all(f["forced_recovered"] <= 0.15 and f["pipeline_recovered"] <= 0.15
                for f in frac.values()))
    arm_b = dict(G7a=all(s["armb_reject_frac_after"] <= 0.25 for s in sums),
                 G7b=all(abs(s["armb_delta_median"]) <= 5 for s in sums),
                 G7e=all(s["armb_iqr_change_pct"] >= -10 for s in sums))
    (RES / "results_v1.json").write_text(json.dumps(
        dict(gates_arm_A=gates, gates_arm_B=arm_b, g7f=frac, images=sums), indent=1))
    log(f"gates A {gates}")
    log(f"gates B {arm_b}")
    log("end")


if __name__ == "__main__":
    main()
