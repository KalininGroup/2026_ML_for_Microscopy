"""Is there a third dark line midway between the two that rule (b) measures? TRAIN images only.
core.py and separation.py are used, never changed. Criteria written first:
results/third_line/criteria_third_line.json

Usage: python third_line_v1.py [--smoke]     (seed 0, random control profiles)
"""
import csv
import json
import sys
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.signal import find_peaks

sys.path.insert(0, "app")
import core                                                     # noqa: E402
import separation as sep                                        # noqa: E402
import verify_core as vc                                        # noqa: E402
from profile_all import CASES, load                             # noqa: E402
from profile_check import END_MARGIN_PX, OUT                    # noqa: E402

SEED, STEP, NEAR, K, FAR_NM, N_RANDOM = 0, 25.0, 20.0, 3.0, 500.0, 400
SHIFTED = (-250, -200, 200, 250)
GROUPS = {"3.38": ["17", "26"], "5.51": ["11", "28", "38"]}
G = sep.GRID
RES = OUT / "third_line"


def minima(m, px):
    """All local minima of one profile: offset (nm), depth (sigma), width at half depth (nm)."""
    s = ndi.gaussian_filter1d(m["raw"](G), px)
    idx, p = find_peaks(-s, prominence=0, width=0, rel_height=0.5)
    return np.c_[G[idx], p["prominences"] / m["sigma"], p["widths"]]


def profile(m, px, pos, piece):
    return dict(min=minima(m, px), y=m["raw"](G), readable=m["reason"] == "", pos=pos,
                piece=piece, t=(m["t_left"], m["t_right"]))


def along(img, px, polys, limit=None):
    """Profiles every 25 nm along polylines, the same positions as core.measure_lines."""
    out, total = [], 0.0
    H, W = img.shape
    for li, poly in enumerate(polys):
        path, s_px = core.pixel_path(poly, 1.0)
        if len(path) < 2:
            continue
        s_nm = s_px * px
        arc = np.arange(STEP / 2, s_nm[-1], STEP)
        idx = np.clip(np.searchsorted(s_nm, arc), 0, len(path) - 1)
        r, c = path[idx].T
        e = END_MARGIN_PX
        inside = (r >= e) & (r < H - e) & (c >= e) & (c < W - e)
        arc, idx = arc[inside], idx[inside]
        if limit is not None:
            arc, idx = arc[:limit - len(out)], idx[:limit - len(out)]
        if len(idx):
            for m, a in zip(core.measure_points(img, px, path, idx), arc):
                out.append(profile(m, px, (total + a) / 1000, li))
        total += s_nm[-1]
        if limit is not None and len(out) >= limit:
            break
    return out


def random_profiles(img, mask, px, rng, n):
    """Profiles at random places far from any annotation, until n of them are readable."""
    far = ndi.distance_transform_edt(~mask) * px > FAR_NM
    e = int(300 / px) + END_MARGIN_PX
    far[:e], far[-e:], far[:, :e], far[:, -e:] = False, False, False, False
    pts = np.argwhere(far)
    out, good = [], 0
    t = np.arange(-20, 21)
    while good < n:
        r, c = pts[rng.integers(len(pts))]
        a = rng.uniform(0, np.pi)
        path = np.rint(np.c_[r + t * np.sin(a), c + t * np.cos(a)]).astype(int)
        p = profile(core.measure_points(img, px, path, [20])[0], px, np.nan, -1)
        out.append(p)
        good += p["readable"]
    return out


def deepest_central(p, centre=0.0):
    m = p["min"]
    c = m[(np.abs(m[:, 0] - centre) <= NEAR) & (m[:, 1] > K)]
    return None if len(c) == 0 else c[np.argmax(c[:, 1])]


def has_five(p):
    m = p["min"][p["min"][:, 1] > K]
    return (deepest_central(p) is not None
            and bool(((m[:, 0] >= -150) & (m[:, 0] < -NEAR)).any())
            and bool(((m[:, 0] > NEAR) & (m[:, 0] <= 150)).any()))


def answers(prof):
    """The three questions over the readable profiles."""
    r = [p for p in prof if p["readable"]]
    cen = [deepest_central(p) for p in r]
    flank_d, flank_w = [], []
    for p, c in zip(r, cen):
        if c is None:
            continue
        near = [p["min"][np.argmin(np.abs(p["min"][:, 0] - t))] for t in p["t"]]
        flank_d += [x[1] for x in near]
        flank_w += [x[2] for x in near]
    found = [c for c in cen if c is not None]
    med = lambda v: round(float(np.median(v)), 2) if len(v) else np.nan
    return dict(n_readable=len(r), frac_central=round(len(found) / max(len(r), 1), 3),
                central_depth_sigma=med([c[1] for c in found]), flank_depth_sigma=med(flank_d),
                central_width_nm=med([c[2] for c in found]), flank_width_nm=med(flank_w),
                frac_shifted_windows=round(float(np.mean(
                    [deepest_central(p, x) is not None for p in r for x in SHIFTED])), 3),
                frac_five_part=round(float(np.mean([has_five(p) for p in r])), 3),
                frac_rule_b_line_within_20nm=round(float(np.mean(
                    [min(abs(p["t"][0]), abs(p["t"][1])) <= NEAR for p in r])), 3))


def aligned(prof, own):
    """Mean profile over readable profiles: on the line (own=False) or on each profile's own
    central minimum (own=True, profiles without one are left out)."""
    stack = []
    for p in prof:
        if not p["readable"]:
            continue
        if not own:
            stack.append(p["y"])
            continue
        c = deepest_central(p)
        if c is not None:
            stack.append(np.interp(G + c[0], G, p["y"], left=np.nan, right=np.nan))
    return np.nanmean(stack, axis=0), len(stack)


def centre_trough(curve):
    """(offset, depth in grey) of the deepest dip of a mean profile within +/-20 nm, else None."""
    ok = np.isfinite(curve)
    idx, p = find_peaks(-curve[ok], prominence=0)
    x = G[ok][idx]
    near = np.abs(x) <= NEAR
    if not near.any():
        return None
    k = np.argmax(p["prominences"][near])
    return float(x[near][k]), round(float(p["prominences"][near][k]), 2)


def operator_lines(n):
    out = {}
    for k in range(1, 6):
        with open(OUT / "operator_study" / f"op_{n}_{k}.csv") as f:
            text = f.read().splitlines()
        stated = float(next(x for x in text if "median_nm" in x).split("median_nm:")[1].split(";")[0])
        rows = list(csv.DictReader(x for x in text if not x.startswith("#")))
        polys = [np.array([[float(r["x_px"]), float(r["y_px"])] for r in rows if r["line"] == li])
                 for li in sorted({r["line"] for r in rows})]
        out[f"op_{n}_{k}"] = (polys, stated)
    return out


def write(name, rows):
    with open(RES / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def minima_rows(image, source, prof):
    return [dict(image=image, source=source, piece=p["piece"], pos_um=round(p["pos"], 4),
                 readable=int(p["readable"]), offset_nm=int(o), depth_sigma=round(float(d), 2),
                 width_nm=round(float(w), 1)) for p in prof for o, d, w in p["min"]]


def main():
    smoke = "--smoke" in sys.argv
    crit = json.loads((RES / "criteria_third_line.json").read_text())
    assert crit["written_before_running"]
    start = datetime.now()
    rng = np.random.default_rng(SEED)
    data, rows_min, rows_rand, summary = {}, [], [], []
    for n in (["17"] if smoke else vc.TRAIN):
        annot, clean = [(a, c) for nm, a, c in CASES if nm == f"TEM {n}"][0]
        mask, img, _, px = load(annot, clean)
        mask = mask.astype(bool)
        polys = vc.skeleton_polylines(mask)
        exp = along(img, px, polys, limit=20 if smoke else None)
        rnd = random_profiles(img, mask, px, rng, 20 if smoke else N_RANDOM)
        if smoke:
            print("smoke TEM 17 expert:", answers(exp))
            print("smoke TEM 17 random:", answers(rnd))
            print(f"start {start:%H:%M:%S} end {datetime.now():%H:%M:%S}")
            return
        r = core.measure_lines(img, px, polys)          # positions must be the app's own
        assert len(exp) == len(r["used"]) and sum(p["readable"] for p in exp) == r["n_used"]
        ops = []
        if n in ("17", "38"):
            for source, (lines, stated) in operator_lines(n).items():
                again = core.measure_lines(img, px, lines)["median_sep_nm"]
                print(f"{source}: median rebuilt {again:.1f} nm, exported {stated:.1f} nm")
                prof = along(img, px, lines)
                ops += prof
                rows_min += minima_rows(f"TEM {n}", source, prof)
        rows_min += minima_rows(f"TEM {n}", "expert", exp)
        rows_rand += minima_rows(f"TEM {n}", "random", rnd)
        data[n] = dict(px=px, expert=exp, random=rnd, operator=ops)
        a, z = answers(exp), answers(rnd)
        o = answers(ops) if ops else {}
        row = dict(image=f"TEM {n}", px_nm=round(px, 3), **a,
                   frac_random=z["frac_central"], random_depth_sigma=z["central_depth_sigma"],
                   G11_image_over_half=a["frac_central"] > 0.5 and a["central_depth_sigma"] > K,
                   beats_random_by_15=a["frac_central"] - z["frac_central"] >= 0.15)
        for key in ("n_readable", "frac_central", "central_depth_sigma", "central_width_nm",
                    "frac_five_part"):
            row[f"operator_{key}"] = o.get(key, "")
        summary.append(row)
        print({k: v for k, v in row.items()})

    write("minima_by_profile.csv", rows_min)
    write("minima_random_control.csv", rows_rand)
    write("third_line_summary.csv", summary)
    g11 = sum(s["G11_image_over_half"] for s in summary) >= 3
    beats = sum(s["beats_random_by_15"] for s in summary) >= 3
    curves = figure(data)
    out = dict(G11_fires=bool(g11), beats_random_rule=bool(beats),
               called_supported=bool(g11 and beats), mean_profiles=curves)
    (RES / "results_third_line.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    print(f"start {start:%H:%M:%S} end {datetime.now():%H:%M:%S} seed {SEED}")


def figure(data):
    blue, orange, green, muted = "#2a78d6", "#eb6834", "#008300", "#8a8985"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), facecolor="#fcfcfb")
    bins = np.arange(-245, 246, 10)
    curves = {}
    for col, (g, names) in enumerate(GROUPS.items()):
        pool = {k: [p for n in names for p in data[n][k]] for k in ("expert", "random", "operator")}
        top, bot = axes[0, col], axes[1, col]
        for key, own, src, colour, ls, label in (
                ("a", False, "expert", blue, "-", "(a) aligned on the expert line"),
                ("b", True, "expert", orange, "-", "(b) aligned on each profile's central dip"),
                ("b_random", True, "random", muted, "--", "(b) same, on random places")):
            y, n = aligned(pool[src], own)
            top.plot(G, y - np.nanmean(y[np.abs(G) <= 200]), color=colour, ls=ls, lw=2,
                     label=f"{label}, n={n}")
            curves[f"{g} {key}"] = dict(n=n, centre_trough=centre_trough(y))
        top.set_xlim(-200, 200)
        top.axvspan(-NEAR, NEAR, color="#e4e3df", zorder=0)
        top.set_title(f"{g} nm/px: mean profile (TEM {', '.join(names)})", loc="left", fontsize=10)
        top.set_ylabel("grey level minus the curve's mean")
        top.legend(frameon=False, fontsize=8, loc="lower left")
        lo, hi = top.get_ylim()
        top.set_ylim(lo - 0.3 * (hi - lo), hi)
        for src, colour, label in (("expert", blue, "expert line"),
                                   ("operator", green, "operator's own lines"),
                                   ("random", muted, "random places")):
            r = [p for p in pool[src] if p["readable"]]
            if not r:
                continue
            off = np.concatenate([p["min"][p["min"][:, 1] > K, 0] for p in r])
            h = np.histogram(off, bins)[0] / len(r)
            bot.step((bins[:-1] + bins[1:]) / 2, h, where="mid", color=colour, lw=1.8,
                     ls="--" if src == "random" else "-", label=f"{label} ({len(r)} profiles)")
        bot.axvspan(-NEAR, NEAR, color="#e4e3df", zorder=0)
        bot.set_xlim(-250, 250)
        bot.set_ylim(0, bot.get_ylim()[1] * 1.3)
        bot.set_title("where the dips deeper than 3σ are", loc="left", fontsize=10)
        bot.set_xlabel("offset from the traced line (nm)")
        bot.set_ylabel("dips per profile per 10 nm")
        bot.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_facecolor("#fcfcfb")
    fig.suptitle("Is there a third dark line at the expert's line? Grey band: ±20 nm",
                 x=0.02, ha="left", fontsize=13)
    fig.text(0.02, 0.012, "Curve (b) has a dip at 0 by construction, also in noise: compare it "
             "with the dashed curve. Neighbouring profiles are not independent. Pixel-size "
             "groups are never pooled.", fontsize=8.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(RES / "figure24_third_line.png", dpi=150)
    plt.close(fig)
    return curves


if __name__ == "__main__":
    main()
