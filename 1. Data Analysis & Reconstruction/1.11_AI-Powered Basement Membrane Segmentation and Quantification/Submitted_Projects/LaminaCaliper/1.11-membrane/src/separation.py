"""PART 1: SEPARATION between the two dark lines across the basement membrane.

Same points, directions and orientation rule as profile_check / profile_views
(200 points per image, higher-background side on the left), clean image.
The mask only says where to look.

Per profile (oriented, on a 1-nm grid from -300 to +300 nm):
  - noise sigma measured on RAW IMAGE PIXELS (pixel centres, no interpolation):
    second differences along image rows and columns in a +/-300 nm square
    around the point, sigma = 1.4826*MAD(d2)/sqrt(6)  (white noise: var(d2)=6 sigma^2)
  - candidate minima located on a smoothed copy (Gaussian, sigma = 1 pixel);
    rule (a) deepest local minimum in [10,150] nm per side,
    rule (b) nearest-to-centre local minimum deeper than 3 sigma
  - each dark line: Gaussian fit  y = B - D exp(-(x-mu)^2 / (2 s^2))  to the raw
    profile sampled 1 pixel apart, window +/- 1.5 x the half-width measured on
    the smoothed copy (at least +/- 2 px); B fixed = local bright maximum
    between the two lines. Gives mu, D, FWHM = 2.355 s; error on mu from the
    fit covariance with the measured sigma (absolute).
    SEPARATION = mu_right - mu_left, error = sqrt(err_left^2 + err_right^2)
  - BRIGHT WIDTH read on the smoothed copy
  - READABLE if both lines are found, both fits succeed and both fitted depths
    D > 3 sigma. Otherwise INTERRUPTED, with the reason.
"""
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.optimize import curve_fit
from skimage.morphology import skeletonize

from profile_check import OUT, trace_segments, pick_points, run_profiles
from profile_all import CASES, SEM_CASE, load

GRID = np.arange(-300, 300.5, 1.0)
SEARCH = (10, 150)
K_SIGMA = 3
N_BOOT = 2000
MAP_IMAGE = "TEM 17"   # chosen before seeing results
RNG = np.random.default_rng(0)
RULE = "a"    # set to "b" from the command line: python separation.py b
SUF = ""


def local_min_idx(s, lo, hi):
    """Index of the deepest strict local minimum of s with GRID in [lo, hi]."""
    i = np.arange(1, len(s) - 1)
    is_min = (s[i] < s[i - 1]) & (s[i] <= s[i + 1])
    i = i[is_min & (GRID[i] >= lo) & (GRID[i] <= hi)]
    return None if len(i) == 0 else int(i[np.argmin(s[i])])


def nearest_deep_min_idx(s, lo, hi, sigma):
    """Rule (b): local minimum in [lo, hi] closest to the centre whose depth
    below the brightest point between it and the centre (0 nm) is > K_SIGMA*sigma."""
    i = np.arange(1, len(s) - 1)
    is_min = (s[i] < s[i - 1]) & (s[i] <= s[i + 1])
    i = i[is_min & (GRID[i] >= lo) & (GRID[i] <= hi)]
    i0 = int(np.argmin(np.abs(GRID)))
    for k in sorted(i, key=lambda k: abs(GRID[k])):
        a, b = sorted((k, i0))
        if s[a:b + 1].max() - s[k] > K_SIGMA * sigma:
            return int(k)
    return None


def cross(s, start, level, step, stop=None):
    """Walk from index start by step until s >= level (step sign gives the
    direction); return interpolated grid position or nan."""
    i = start
    stop = (len(s) - 1 if step > 0 else 0) if stop is None else stop
    while i != stop:
        a, b = s[i], s[i + step]
        if (b >= level) if level >= s[start] else (b <= level):
            f = (level - a) / (b - a) if b != a else 0.0
            return GRID[i] + step * f
        i += step
    return np.nan


GFAC = 2 * np.sqrt(2 * np.log(2))   # FWHM = GFAC * s


def fit_line(raw, t0, hw, B, px, sigma):
    """Gaussian dip with fixed baseline B, fitted on raw samples 1 px apart.
    Returns (mu, err_mu, D, fwhm) or None if the fit fails."""
    half = max(1.5 * hw, 2 * px)
    x = t0 + px * np.arange(-np.floor(half / px), np.floor(half / px) + 1)
    y = raw(x)
    f = lambda x, mu, D, s: B - D * np.exp(-(x - mu) ** 2 / (2 * s ** 2))
    lo = [x[0], 0.0, px / 4]
    hi = [x[-1], np.inf, 2 * half]
    p0 = [t0, max(B - y.min(), 1.0), np.clip(hw / np.sqrt(2 * np.log(2)), lo[2] * 1.01, hi[2] * 0.99)]
    try:
        popt, pcov = curve_fit(f, x, y, p0=p0, sigma=np.full(len(x), sigma),
                               absolute_sigma=True, bounds=(lo, hi), maxfev=4000)
    except (RuntimeError, ValueError):
        return None
    mu, D, sg = popt
    e = np.sqrt(pcov[0, 0]) if np.isfinite(pcov[0, 0]) else np.nan
    # reject fits that ran into the window edges or have undefined errors
    if not np.isfinite(e) or mu - x[0] < px / 2 or x[-1] - mu < px / 2 or sg > 0.98 * hi[2]:
        return None
    return mu, e, D, GFAC * sg


def measure(raw, px, sigma, rule="a"):
    """raw(x) gives the oriented raw profile at positions x (nm).
    rule "a": deepest local minimum per side; "b": nearest-to-centre minimum
    deeper than K_SIGMA*sigma."""
    y = raw(GRID)
    s = ndi.gaussian_filter1d(y, px)  # sigma = 1 pixel, grid is 1 nm
    r = dict(sigma=sigma, t_left=np.nan, t_right=np.nan, sep=np.nan, sep_err=np.nan,
             err_left=np.nan, err_right=np.nan, depth_left=np.nan, depth_right=np.nan,
             fwhm_left=np.nan, fwhm_right=np.nan, bright_width=np.nan,
             bright_pos=np.nan, reason="")
    if rule == "a":
        iL = local_min_idx(s, -SEARCH[1], -SEARCH[0])
        iR = local_min_idx(s, SEARCH[0], SEARCH[1])
    else:
        iL = nearest_deep_min_idx(s, -SEARCH[1], -SEARCH[0], sigma)
        iR = nearest_deep_min_idx(s, SEARCH[0], SEARCH[1], sigma)
    reasons = []
    if iL is None:
        reasons.append("no_min_left")
    if iR is None:
        reasons.append("no_min_right")
    if reasons:
        r["reason"] = "+".join(reasons)
        return r

    ib = iL + int(np.argmax(s[iL:iR + 1]))
    bmax = s[ib]
    r["bright_pos"] = GRID[ib]
    fits = {}
    for side, i in (("left", iL), ("right", iR)):
        d = bmax - s[i]
        lev = s[i] + d / 2
        inner = cross(s, i, lev, +1 if side == "left" else -1)
        outer = cross(s, i, lev, -1 if side == "left" else +1)
        hws = [abs(v - GRID[i]) for v in (inner, outer) if np.isfinite(v)]
        hw = np.mean(hws) if hws else 2 * px
        fit = fit_line(raw, GRID[i], hw, bmax, px, sigma) if d > 0 else None
        if fit is None:
            reasons.append(f"fit_fail_{side}")
            continue
        mu, e, D, fw = fit
        fits[side] = fit
        r.update({f"t_{side}": mu, f"err_{side}": e, f"depth_{side}": D, f"fwhm_{side}": fw})
        if D <= K_SIGMA * sigma:
            reasons.append(f"shallow_{side}")
    if len(fits) == 2:
        r["sep"] = r["t_right"] - r["t_left"]
        r["sep_err"] = np.hypot(r["err_left"], r["err_right"])
        if r["sep"] <= 0:
            reasons.append("lines_crossed")

    # bright width on the smoothed copy
    lev = (bmax + max(s[iL], s[iR])) / 2
    a = cross(s, ib, lev, -1, stop=iL)
    b = cross(s, ib, lev, +1, stop=iR)
    if np.isnan(a) and s[iL] >= lev - 1e-9:
        a = GRID[iL]
    if np.isnan(b) and s[iR] >= lev - 1e-9:
        b = GRID[iR]
    r["bright_width"] = b - a
    r["reason"] = "+".join(reasons)
    return r


def noise_px(a):
    """Noise from raw pixel values (1-D or 2-D array), no interpolation."""
    a = np.asarray(a, float)
    d2 = [np.diff(a, 2, axis=ax).ravel() for ax in range(a.ndim)]
    d2 = np.concatenate(d2)
    return 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6)


def point_noise(img, r0, c0, px):
    h = int(round(300 / px))
    H, W = img.shape
    return noise_px(img[max(r0 - h, 0):min(r0 + h + 1, H), max(c0 - h, 0):min(c0 + h + 1, W)])


def real_noise_levels():
    """Median per-point noise for every image (no measurement)."""
    out = {}
    for name, annot, clean in CASES + [SEM_CASE]:
        mask, img, _, px = load(annot, clean)
        segments, _ = trace_segments(skeletonize(mask))
        picks, _ = pick_points(segments, mask.shape)
        out[name] = (px, float(np.median([point_noise(img, *segments[si][j], px)
                                          for si, j in picks])))
    return out


def analyse(name, annot, clean):
    mask, img, _, px = load(annot, clean)
    return analyse_arrays(name, img, mask, px)


def analyse_arrays(name, img, mask, px):
    """Same pipeline on arrays (used for downsampled and synthetic images)."""
    skel = skeletonize(mask)
    segments, _ = trace_segments(skel)
    picks, elig_len = pick_points(segments, mask.shape)
    dist = ndi.distance_transform_edt(mask)
    rows_old, profs, t_nm = run_profiles(img, mask, px, segments, picks, dist)
    out = []
    for k, (ro, prof) in enumerate(zip(rows_old, profs)):
        flip = ro["bg_right"] > ro["bg_left"]
        sgn = -1.0 if flip else 1.0
        raw = lambda x, prof=prof, sgn=sgn: np.interp(sgn * np.asarray(x), t_nm, prof)
        m = measure(raw, px, point_noise(img, ro["row"], ro["col"], px), rule=RULE)
        m.update(image=name, px=px, idx=k, segment=picks[k][0], row=ro["row"], col=ro["col"],
                 flipped=flip, mask_width_nm=ro["mask_width_nm"],
                 arc_um=k * elig_len / len(picks) * px / 1000,
                 readable=m["reason"] == "")
        out.append(m)
    return out, img, mask, px


def boot_ci(x):
    if len(x) < 2:
        return np.nan, np.nan
    b = np.median(RNG.choice(x, (N_BOOT, len(x))), axis=1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def summary(rows):
    rd = [r for r in rows if r["readable"]]
    sep = np.array([r["sep"] for r in rd])
    fw = np.array([r[f"fwhm_{s}"] for r in rd for s in ("left", "right")])
    bw = np.array([r["bright_width"] for r in rd])
    er = np.array([r["sep_err"] for r in rd])
    lo, hi = boot_ci(sep)
    q10, q90 = np.percentile(sep, [10, 90]) if len(sep) else (np.nan, np.nan)
    return dict(n=len(rows), pct=100 * len(rd) / len(rows),
                med=np.median(sep) if len(sep) else np.nan, lo=lo, hi=hi, q10=q10, q90=q90,
                fwhm=np.nanmedian(fw) if len(fw) else np.nan,
                bw=np.nanmedian(bw) if len(bw) else np.nan,
                err=np.median(er) if len(er) else np.nan,
                sigma=np.median([r["sigma"] for r in rows]))


def print_row(label, px, s):
    print(f"{label:14s} {px:>6s} {s['n']:5d} {s['pct']:7.1f}  "
          f"{s['med']:6.1f} [{s['lo']:5.1f}-{s['hi']:5.1f}]  {s['q10']:5.1f}-{s['q90']:5.1f}  "
          f"{s['err']:6.1f}  {s['fwhm']:6.1f}  {s['bw']:6.1f}  {s['sigma']:5.1f}")


def header():
    print(f"{'image/group':14s} {'px nm':>6s} {'pts':>5s} {'READ%':>7s}  "
          f"{'SEP med [95% CI]':>21s}  {'10-90%':>11s}  {'err':>6s}  {'FWHM':>6s}  "
          f"{'BRIGHT':>6s}  {'noise':>5s}")


def main():
    all_rows, per = [], {}
    keep = {}
    for c in CASES + [SEM_CASE]:
        rows, img, mask, px = analyse(*c)
        all_rows += rows
        per[c[0]] = (rows, px)
        if c[0] == MAP_IMAGE:
            keep = dict(rows=rows, img=img, mask=mask, px=px)

    print("SEP = SEPARATION (nm), CI = bootstrap 95% of the median, err = median "
          "per-profile 1-sigma error on SEP,\nFWHM = median dark-line width, BRIGHT = "
          "median bright width, noise = median profile sigma (grey levels)\n")
    header()
    for name, (rows, px) in per.items():
        print_row(name, f"{px:.2f}", summary(rows))
    print()
    header()
    groups = {"3.38 nm": lambda r: abs(r["px"] - 3.38) < 0.01 and r["image"].startswith("TEM"),
              "5.51 nm": lambda r: abs(r["px"] - 5.51) < 0.01,
              "15.61 nm": lambda r: abs(r["px"] - 15.61) < 0.01,
              "SBF-SEM 7 nm": lambda r: r["image"].startswith("SEM")}
    grows = {}
    for g, f in groups.items():
        grows[g] = [r for r in all_rows if f(r)]
        print_row(g, g.split()[-2] if "SEM" in g else g.split()[0], summary(grows[g]))

    # interruption reasons
    print("\ninterruption reasons (a profile can have more than one):")
    for name, (rows, _) in per.items():
        cnt = {}
        for r in rows:
            for x in filter(None, r["reason"].split("+")):
                x = x.replace("_left", "").replace("_right", "")
                cnt[x] = cnt.get(x, 0) + 1
        n_int = sum(not r["readable"] for r in rows)
        print(f"  {name:9s} interrupted {n_int:3d}: {cnt}")

    # ---- CSV
    cols = ["image", "px", "idx", "segment", "row", "col", "arc_um", "flipped",
            "mask_width_nm", "sigma", "t_left", "t_right", "sep", "sep_err", "err_left",
            "err_right", "depth_left", "depth_right", "fwhm_left", "fwhm_right",
            "bright_width", "bright_pos", "readable", "reason"]
    with open(OUT / f"separation{SUF}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (f"{r[k]:.3f}" if isinstance(r[k], (float, np.floating)) else r[k])
                        for k in cols})

    # ---- figure 1: histogram per group
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"3.38 nm": "tab:blue", "5.51 nm": "tab:green", "15.61 nm": "tab:red",
              "SBF-SEM 7 nm": "tab:purple"}
    bins = np.arange(20, 305, 5)
    for g, rows in grows.items():
        sep = [r["sep"] for r in rows if r["readable"]]
        if sep:
            ax.hist(sep, bins=bins, histtype="step", lw=2, density=True, color=colors[g],
                    label=f"{g}: {len(sep)} readable of {len(rows)}")
    ax.set_xlabel("SEPARATION between the two dark lines (nm)")
    ax.set_ylabel("fraction of readable profiles per nm")
    ax.set_title("SEPARATION by pixel size")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"separation_hist{SUF}.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: along the centre line, image 17
    rows, px = keep["rows"], keep["px"]
    x = np.array([r["arc_um"] for r in rows])
    rd = np.array([r["readable"] for r in rows])
    sep = np.array([r["sep"] for r in rows])
    er = np.array([r["sep_err"] for r in rows])
    seg = np.array([r["segment"] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.errorbar(x[rd], sep[rd], yerr=er[rd], fmt="o", ms=3, color="tab:blue", lw=0.8,
                label=f"readable ({rd.sum()}), error bar = 1σ")
    ymark = np.nanmax(sep[rd]) + 20 if rd.any() else 200
    ax.plot(x[~rd], np.full((~rd).sum(), ymark), "x", color="tab:orange", ms=6,
            label=f"interruption ({(~rd).sum()})")
    for b in x[1:][np.diff(seg) != 0]:
        ax.axvline(b, color="0.85", lw=0.8, zorder=0)
    ax.set_xlabel("position along the mask centre line (µm); grey lines = segment boundaries")
    ax.set_ylabel("SEPARATION (nm)")
    ax.set_title(f"{MAP_IMAGE} ({px:.2f} nm/px): SEPARATION along the membrane")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / f"separation_along_17{SUF}.png", dpi=150)
    plt.close(fig)

    # ---- figure 3: map on the image
    img, mask = keep["img"], keep["mask"]
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img, cmap="gray", interpolation="none", vmin=0, vmax=255)
    ax.contour(mask, [0.5], colors="yellow", linewidths=0.3, alpha=0.6)
    rr = np.array([r["row"] for r in rows]); cc = np.array([r["col"] for r in rows])
    ax.scatter(cc[rd], rr[rd], s=18, c="tab:blue", edgecolors="white", linewidths=0.5,
               label=f"readable ({rd.sum()})")
    ax.scatter(cc[~rd], rr[~rd], s=22, c="tab:orange", marker="X", edgecolors="black",
               linewidths=0.4, label=f"interruption ({(~rd).sum()})")
    ax.set_title(f"{MAP_IMAGE}: readable vs interrupted points (mask outline in yellow)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(OUT / f"separation_map_17{SUF}.png", dpi=150)
    plt.close(fig)
    print(f"\nsaved (suffix '{SUF}'): results/separation.csv, separation_hist.png, "
          "separation_along_17.png, separation_map_17.png")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "b":
        RULE, SUF = "b", "_ruleb"
    elif len(sys.argv) > 1 and sys.argv[1] == "a2":   # rule (a), Gaussian-fit method
        RULE, SUF = "a", "_rulea_v2"
    print(f"selection rule: {RULE}")
    main()
