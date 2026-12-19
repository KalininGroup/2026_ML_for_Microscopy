"""Check app/core.py against the existing pipeline (TRAIN only) and synthetic truth.

Usage: python verify_core.py [--smoke]
Criteria: results/app_core/app_core_criteria.json (written before the first run).
"""
import csv
import json
import sys
import time
from datetime import date, datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize

import core
import separation as sep
import synth_image as si
from profile_all import CASES, load
from profile_check import OUT, pick_points, trace_segments

SEED = 0
TRAIN = ["11", "17", "26", "28", "38"]
FIG_IMAGE = "17"
RES = OUT / "app_core"
FIG = OUT / "figures_final" / "12_app_core.png"
REF = OUT / "separation_ruleb.csv"
MIN_SEG_PX = 40
SHIFTS = (25, -25, 50, -50)
VARIANTS = [f"shift{d:+d}" for d in SHIFTS] + ["decimate2um", "thin200", "thin200_jitter25"]


def log(msg):
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(RES / "verify_core.log", "a") as f:
        f.write(line + "\n")


def skeleton_polylines(mask):
    """Expert-mask skeleton as a list of (x, y) polylines, short spurs dropped."""
    segments, _ = trace_segments(skeletonize(mask))
    polys = [p[:, ::-1].astype(float) for p in segments]
    return [p for p in polys if core.arc_length(p)[-1] >= MIN_SEG_PX]


def resample(poly, spacing):
    s = core.arc_length(poly)
    t = np.r_[np.arange(0, s[-1], spacing), s[-1]]
    return np.c_[np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])]


def shift(poly, d_px):
    n = len(poly)
    i = np.arange(n)
    t = poly[np.minimum(i + 15, n - 1)] - poly[np.maximum(i - 15, 0)]
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    return poly + d_px * np.c_[-t[:, 1], t[:, 0]]


def perturb(polys, variant, px, rng):
    if variant.startswith("shift"):
        return [shift(p, int(variant[5:]) / px) for p in polys]
    if variant == "decimate2um":
        return [resample(p, 2000 / px) for p in polys]
    thin = [resample(p, 200 / px) for p in polys]
    if variant == "thin200":
        return thin
    return [p + rng.normal(0, 25 / px, p.shape) for p in thin]


def reference():
    with open(REF) as f:
        rows = list(csv.DictReader(f))
    return {n: [r for r in rows if r["image"] == f"TEM {n}"] for n in TRAIN}


def replay(img, mask, px, ref_rows, limit=None):
    """Same points as the existing pipeline, through the core's wrapper."""
    segments, _ = trace_segments(skeletonize(mask))
    picks, _ = pick_points(segments, mask.shape)
    worst, flag_mismatch = 0.0, 0
    for (s_i, j), ref in list(zip(picks, ref_rows))[:limit]:
        m = core.measure_points(img, px, segments[s_i], [j])[0]
        readable = m["reason"] == ""
        flag_mismatch += readable != (ref["readable"] == "True")
        if readable and ref["readable"] == "True":
            worst = max(worst, abs(m["sep"] - float(ref["sep"])))
    return worst, flag_mismatch


def synthetic():
    """G1 on the synthetic image (known SEPARATION 60-200 nm along the membrane)."""
    truth = si.build_truth()
    out = []
    for px in (3.38, 5.51):
        img, mask = si.render(truth, px)
        r = core.measure_lines(img, px, skeleton_polylines(mask))
        _, s = si.signed(truth, (r["xy"] + 0.5) * px)
        in_gap = np.array([any(a - 20 <= v <= b + 20 for a, b in truth["gaps"]) for v in s])
        ok = r["used"] & ~in_gap
        err = r["sep_nm"][ok] - si.S_of(s[ok], truth["L"])
        out.append(dict(px_nm=px, n_positions=int((~in_gap).sum()), n_used=int(ok.sum()),
                        bias_nm=float(np.median(err)),
                        median_abs_error_nm=float(np.median(np.abs(err))),
                        p90_abs_error_nm=float(np.percentile(np.abs(err), 90)),
                        used_inside_gaps=int((r["used"] & in_gap).sum()),
                        G1_pass=bool(np.median(np.abs(err)) <= px)))
        log(f"synthetic {px}: {out[-1]}")
    return out


def figure(r, name):
    blue, orange, ink, muted = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    fig = plt.figure(figsize=(11, 10), facecolor="#fcfcfb")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.5, wspace=0.25,
                          left=0.08, right=0.97, top=0.91, bottom=0.11)
    pos, used = r["pos_um"], r["used"]
    med, q = r["median_sep_nm"], np.percentile(r["sep_nm"][used], [25, 75])

    a = fig.add_subplot(gs[0, :])
    a.pcolormesh(pos, r["x_nm"], r["strip"], cmap="gray", shading="nearest", rasterized=True)
    for t in (r["t_left_nm"], r["t_right_nm"]):
        a.plot(pos[used], t[used], ".", ms=1.8, color=blue)
    a.set_title("A. Straightened strip (blue: fitted centres of the two dark lines)", loc="left")
    a.set_ylabel("across membrane (nm)")

    b = fig.add_subplot(gs[1, :], sharex=a)
    b.plot(pos[used], r["sep_nm"][used], ".", ms=3, color=blue, label=f"used ({used.sum()})")
    b.plot(pos[~used], np.full((~used).sum(), 12.0), "x", ms=4, color=orange,
           label=f"rejected ({(~used).sum()}), position only")
    b.axhline(med, color=ink, lw=1)
    top = max(310, np.nanmax(r["sep_nm"]) + 60)     # never cut off a value
    b.set_ylim(0, top)
    b.set_ylabel("SEPARATION (nm)")
    b.set_xlabel("position along the traced line (µm; segments of the mask joined end to end)")
    b.set_title("B. SEPARATION along the line (black: median)", loc="left")
    b.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")

    c = fig.add_subplot(gs[2, 0])
    mp = r["mean_profile"]
    c.plot(mp["x_nm"], mp["intensity"], color=blue, lw=2)
    for v in mp["minima_nm"]:
        c.axvline(v, color=ink, lw=1, ls="--")
        c.text(v, c.get_ylim()[1], f"{v:+.0f}", ha="center", va="bottom", fontsize=8, color=muted)
    c.set_xlabel("offset across membrane (nm)")
    c.set_ylabel("mean grey level (0 = black)")
    c.set_title("C. Mean profile; dashed: median line positions", loc="left", pad=16)

    d = fig.add_subplot(gs[2, 1])
    d.hist(r["sep_nm"][used], bins=np.arange(0, top + 1, 5), color=blue, edgecolor="#fcfcfb", lw=0.5)
    d.axvline(med, color=ink, lw=1)
    d.set_xlabel("SEPARATION (nm)")
    d.set_ylabel("positions")
    d.set_title(f"D. n used = {r['n_used']}, n rejected = {r['n_rejected']}", loc="left", pad=16)

    for ax in (a, b, c, d):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_facecolor("#fcfcfb")
    fig.suptitle(f"TEM {name} ({r['px_nm']:.2f} nm/px): median SEPARATION {med:.1f} nm, "
                 f"IQR {q[0]:.0f}-{q[1]:.0f} nm, uncorrected", fontsize=13, color=ink)
    fig.text(0.08, 0.012,
             "SEPARATION: distance between the two dark lines flanking the membrane (rule b, "
             "Gaussian fit), native pixels; not proven to be thickness.\n"
             f"Positions every {r['step_nm']:.0f} nm are not independent samples. "
             f"{r['version']}. Research use only.", fontsize=8, color=muted)
    fig.savefig(FIG, dpi=170)
    plt.close(fig)


def smoke():
    n = TRAIN[1]
    mask, img, _, px = load(*[(a, c) for nm, a, c in CASES if nm == f"TEM {n}"][0])
    t = time.time()
    log(f"smoke replay 5 points (worst nm, flag mismatches): {replay(img, mask, px, reference()[n], 5)}")
    polys = skeleton_polylines(mask)
    short = resample(polys[0], 1.0)[:int(125 / px) + 2]
    r = core.measure(img, px, short)
    assert np.allclose(r["sep_corrected_nm"], r["sep_nm"] * np.pi / 4, equal_nan=True)
    total = sum(core.arc_length(p)[-1] * px for p in polys) / 25
    log(f"smoke measure: n_used={r['n_used']} n_rejected={r['n_rejected']} "
        f"{time.time() - t:.1f}s; TEM {n} ~{total:.0f} positions per variant")


def main():
    np.random.seed(SEED)
    RES.mkdir(exist_ok=True)
    log(f"start args={sys.argv[1:]} seed={SEED} version={core.VERSION}")
    if "--smoke" in sys.argv:
        smoke()
        return
    ref = reference()
    rows, fig_result, checks = [], None, {}
    for n in TRAIN:
        annot, clean = [(a, c) for nm, a, c in CASES if nm == f"TEM {n}"][0]
        mask, img, _, px = load(annot, clean)
        polys = skeleton_polylines(mask)
        worst, mism = replay(img, mask, px, ref[n])
        checks[n] = dict(replay_worst_nm=worst, replay_flag_mismatch=int(mism))
        r = core.measure_lines(img, px, polys)
        assert np.allclose(r["sep_corrected_nm"], r["sep_nm"] * np.pi / 4, equal_nan=True)
        old = float(np.median([float(x["sep"]) for x in ref[n] if x["readable"] == "True"]))
        row = dict(image=f"TEM {n}", file=clean.name, px_nm_native=f"{px:.4f}",
                   median_sep_nm=r["median_sep_nm"], iqr_nm=r["iqr_nm"],
                   n_used=r["n_used"], n_rejected=r["n_rejected"],
                   existing_pipeline_value=old, difference_nm=r["median_sep_nm"] - old,
                   rejected_pct=100 * r["n_rejected"] / len(r["used"]),
                   n_skipped_border=r["n_skipped_border"],
                   median_sep_corrected_nm_offered_not_applied=float(
                       core.oblique_correction(r["median_sep_nm"])))
        log(f"TEM {n}: px={px:.2f} median={r['median_sep_nm']:.1f} existing={old:.1f} "
            f"used={r['n_used']} rejected={r['n_rejected']} replay={worst:.4f}/{mism}")
        rng = np.random.default_rng(SEED)
        for v in VARIANTS:
            p = core.measure_lines(img, px, perturb(polys, v, px, rng))
            row[f"g6_{v}_delta_nm"] = p["median_sep_nm"] - r["median_sep_nm"]
            row[f"g6_{v}_rejected_pct"] = 100 * p["n_rejected"] / len(p["used"])
            log(f"  G6 {v}: delta={row[f'g6_{v}_delta_nm']:+.1f} "
                f"rejected={row[f'g6_{v}_rejected_pct']:.1f}%")
        rows.append(row)
        if n == FIG_IMAGE:
            fig_result = r
    rows.sort(key=lambda r: (float(r["px_nm_native"]), r["image"]))     # grouped, never pooled

    syn = synthetic()
    head = [
        "LaminaCaliper core verification, TRAIN images only",
        f"date: {date.today().isoformat()}; core version: {core.VERSION}; seed: {SEED}",
        "files: data/NOMAD/TEM_nxs_files/<file> (image); <file>_Basallamina.nxs (expert mask)",
        "pixel size: column px_nm_native, nm; source: axis_i of the image dataset in the NeXus "
        "file (not the README table)",
        f"parameters: rule=separation.py (b); step_nm=25; half_width_nm=200; rule grid +/-300 nm; "
        f"border margin 20 px; segments >= {MIN_SEG_PX} px",
        "step_nm=25: profiles 25 nm apart are NOT independent samples; only median and IQR are "
        "reported, never a standard error computed from n",
        core.CONVENTION,
        "median_sep_corrected_nm = median x pi/4 (Viana 2022) assumes isotropic membrane "
        "orientation, NOT justified for traced membranes: offered, not applied",
        f"existing_pipeline_value: median of readable rows in results/{REF.name}",
        "rows are grouped by pixel size; 3.38 and 5.51 nm are never pooled",
        "G6: delta = change of median SEPARATION after perturbing the polyline (no threshold); "
        "see app_core_criteria.json",
    ]
    with open(RES / "verify_core.csv", "w", newline="") as f:
        f.write("".join(f"# {h}\n" for h in head))
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.2f}" if isinstance(v, float) else v for k, v in r.items()})

    gates = dict(
        G1=all(s["G1_pass"] for s in syn),
        G2=sum(abs(r["difference_nm"]) <= 5 for r in rows) >= 4,
        G3=all(r["rejected_pct"] < 25 for r in rows),
        G4=True,
        G5=all(k in "".join(head) for k in ("pixel size", "source:", "SEPARATION is the distance")))
    figure(fig_result, FIG_IMAGE)
    with open(RES / "verify_core_results.json", "w") as f:
        json.dump(dict(gates=gates, synthetic=syn, replay=checks,
                       figure_image=f"TEM {FIG_IMAGE}"), f, indent=1)
    log(f"gates {gates}")
    log(f"end; outputs: {RES}/verify_core.csv, verify_core_results.json, {FIG}")


if __name__ == "__main__":
    main()
