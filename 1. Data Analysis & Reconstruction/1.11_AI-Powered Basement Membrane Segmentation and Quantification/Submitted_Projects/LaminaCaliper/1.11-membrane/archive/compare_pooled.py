"""After the PART 1 re-run (Gaussian-fit method):
 1. FWHM per image (rule b) against the synthetic calibration
 2. rule (a) vs rule (b) on the same real profiles
 3. POOLED measurement: same two-Gaussian measurement on the averaged
    oriented profile of all 200 points, error by bootstrap over profiles
 4. interruptions: reasons and whether they cluster along the membrane
Reads results/separation_rulea_v2.csv and results/separation_ruleb.csv.
"""
import csv

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from profile_check import OUT, trace_segments, pick_points, run_profiles
from profile_all import CASES, SEM_CASE, load
from separation import GRID, measure, point_noise

# synthetic calibration (synth_check.py, rule b, no distractor, S >= 100):
# measured FWHM for true 8 nm lines / true 40 nm lines
CAL = {3.38: (12.9, 44.0), 5.51: (14.5, 44.2), 15.61: (25.0, 45.2), 7.0: (np.nan, np.nan)}
N_BOOT = 300
rng = np.random.default_rng(0)


def group(px, name):
    return "SBF-SEM 7" if name.startswith("SEM") else f"{px:.2f}"


def fwhm_section(b):
    print("=== 1. dark-line FWHM, rule (b), readable profiles, both lines ===")
    print("synthetic reading of true 8 nm lines / true 40 nm lines in brackets")
    print(f"{'image':9s} {'px':>6s} {'n lines':>7s} {'median':>7s} {'IQR':>13s} | "
          f"{'cal 8nm':>7s} {'cal 40nm':>8s} | {'< mid%':>6s}")
    rows = []
    for name, d in list(b.groupby("image", sort=False)) + \
            [(f"pooled {g}", d) for g, d in b.groupby("grp", sort=False)]:
        r = d[d.readable]
        fw = pd.concat([r.fwhm_left, r.fwhm_right]).dropna().values
        if len(fw) == 0:
            continue
        px = d.px.iloc[0]
        c8, c40 = CAL[round(px, 2)]
        mid = (c8 + c40) / 2
        q25, q50, q75 = np.percentile(fw, [25, 50, 75])
        print(f"{name:9s} {px:6.2f} {len(fw):7d} {q50:7.1f} {q25:6.1f}-{q75:6.1f} | "
              f"{c8:7.1f} {c40:8.1f} | {100*np.mean(fw < mid):6.0f}")
        rows.append((name, px, fw))
    # histogram per pixel group
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, g in zip(axs, ("3.38", "5.51")):
        r = b[(b.grp == g) & b.readable]
        fw = pd.concat([r.fwhm_left, r.fwhm_right]).dropna()
        ax.hist(fw, bins=np.arange(0, 121, 3), color="0.6")
        c8, c40 = CAL[float(g)]
        ax.axvline(c8, color="tab:blue", lw=2, label=f"synthetic 8 nm line reads {c8}")
        ax.axvline(c40, color="tab:red", lw=2, label=f"synthetic 40 nm line reads {c40}")
        ax.axvline(np.median(fw), color="k", ls="--", label=f"real median {np.median(fw):.1f}")
        ax.set_title(f"{g} nm/px: {len(fw)} dark lines")
        ax.set_xlabel("fitted dark-line FWHM (nm)")
        ax.legend(frameon=False, fontsize=8)
    axs[0].set_ylabel("number of lines")
    fig.suptitle("Real dark-line widths vs synthetic calibration (blur 7 nm assumed)")
    fig.tight_layout()
    fig.savefig(OUT / "fwhm_hist.png", dpi=150)
    plt.close(fig)


def rules_section(a, b):
    print("\n=== 2. rule (a) vs rule (b) on the same profiles ===")
    m = a.merge(b, on=["image", "idx"], suffixes=("_a", "_b"))
    print(f"{'image':9s} {'both read':>9s} | {'med a':>6s} {'med b':>6s} {'med a-b':>7s} | "
          f"{'agree<=10nm':>11s} {'a wider>10':>10s} {'b wider>10':>10s} | {'side moved out (a)':>18s}")
    for name, d in list(m.groupby("image", sort=False)) + [("all TEM", m[m.image.str.startswith("TEM")])]:
        both = d[d.readable_a & d.readable_b]
        if len(both) == 0:
            print(f"{name:9s} {0:9d}")
            continue
        diff = both.sep_a - both.sep_b
        out_l = (both.t_left_a < both.t_left_b - 10).mean()
        out_r = (both.t_right_a > both.t_right_b + 10).mean()
        print(f"{name:9s} {len(both):9d} | {both.sep_a.median():6.1f} {both.sep_b.median():6.1f} "
              f"{diff.median():+7.1f} | {100*(diff.abs() <= 10).mean():10.0f}% "
              f"{100*(diff > 10).mean():9.0f}% {100*(diff < -10).mean():9.0f}% | "
              f"L {100*out_l:4.0f}%  R {100*out_r:4.0f}%")
    return m


def oriented_profiles(name, annot, clean):
    mask, img, _, px = load(annot, clean)
    segments, _ = trace_segments(skeletonize(mask))
    picks, _ = pick_points(segments, mask.shape)
    dist = ndi.distance_transform_edt(mask)
    rows, profs, t_nm = run_profiles(img, mask, px, segments, picks, dist)
    P, sig = [], []
    for ro, prof in zip(rows, profs):
        sgn = -1.0 if ro["bg_right"] > ro["bg_left"] else 1.0
        P.append(np.interp(sgn * GRID, t_nm, prof))
        sig.append(point_noise(img, ro["row"], ro["col"], px))
    return np.array(P), float(np.median(sig)), px


def pooled_fit(P, sig, px, rule):
    mean = P.mean(0)
    raw = lambda x, m=mean: np.interp(x, GRID, m)
    return measure(raw, px, sig / np.sqrt(len(P)), rule=rule)


def pooled_section():
    print("\n=== 3. POOLED measurement: two Gaussians fitted to the averaged oriented profile ===")
    print("(all 200 profiles; error = SD over bootstrap resamples of the profiles; "
          "fail% = resamples where the fit gave no separation)")
    print(f"{'image':9s} {'px':>6s} {'rule':>4s} | {'SEP pooled':>10s} {'± boot SD':>9s} {'fail%':>5s} | "
          f"{'FWHM L/R':>13s} | {'lines at (nm)':>15s}")
    out = []
    for case in CASES + [SEM_CASE]:
        P, sig, px = oriented_profiles(*case)
        for rule in ("a", "b"):
            r = pooled_fit(P, sig, px, rule)
            bs = []
            for _ in range(N_BOOT):
                rb = pooled_fit(P[rng.integers(0, len(P), len(P))], sig, px, rule)
                bs.append(rb["sep"] if rb["reason"] == "" else np.nan)
            bs = np.array(bs)
            sd = np.nanstd(bs)
            fail = np.mean(np.isnan(bs))
            ok = r["reason"] == ""
            print(f"{case[0]:9s} {px:6.2f} {rule:>4s} | "
                  + (f"{r['sep']:10.1f} {sd:9.1f}" if ok else f"{'—':>10s} {'':9s}")
                  + f" {100*fail:5.0f} | {r['fwhm_left']:6.1f}/{r['fwhm_right']:6.1f} | "
                  f"{r['t_left']:6.1f} {r['t_right']:+7.1f}"
                  + ("" if ok else f"  [{r['reason']}]"))
            out.append(dict(image=case[0], px=px, rule=rule, sep=r["sep"] if ok else np.nan,
                            boot_sd=sd, boot_fail=fail, fwhm_left=r["fwhm_left"],
                            fwhm_right=r["fwhm_right"], t_left=r["t_left"],
                            t_right=r["t_right"], reason=r["reason"]))
    with open(OUT / "pooled_fit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})


def interruption_section(b):
    print("\n=== 4. interruptions, rule (b) ===")
    print("cluster = P(next point interrupted | this one interrupted), same segment; "
          "random expectation = overall rate")
    print(f"{'image':9s} {'int%':>5s} | {'fit_fail':>8s} {'no_min':>6s} {'shallow':>7s} {'crossed':>7s} | "
          f"{'cluster':>7s} {'random':>6s}")
    for name, d in b.groupby("image", sort=False):
        d = d.sort_values("idx")
        it = ~d.readable.values
        reason = d.reason.fillna("")
        cnt = {k: int(reason.str.contains(k).sum()) for k in ("fit_fail", "no_min", "shallow", "lines_crossed")}
        same = d.segment.values[1:] == d.segment.values[:-1]
        pairs = it[:-1] & same
        clus = (it[1:][pairs]).mean() if pairs.sum() else np.nan
        print(f"{name:9s} {100*it.mean():5.1f} | {cnt['fit_fail']:8d} {cnt['no_min']:6d} "
              f"{cnt['shallow']:7d} {cnt['lines_crossed']:7d} | {clus:7.2f} {it.mean():6.2f}")


def main():
    a = pd.read_csv(OUT / "separation_rulea_v2.csv")
    b = pd.read_csv(OUT / "separation_ruleb.csv")
    for d in (a, b):
        d["grp"] = [group(p, n) for p, n in zip(d.px, d.image)]
    fwhm_section(b)
    rules_section(a, b)
    interruption_section(b)
    pooled_section()
    print("\nsaved: results/fwhm_hist.png, results/pooled_fit.csv")


if __name__ == "__main__":
    main()
