"""Turn the raw per-frame CSVs into the tables the write-up cites.

Every number in README.md, SUMMARY.md and the deck comes from a file this
script writes.
"""
import os
import sys
import csv
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
LEVELS = [50, 80, 90, 95]


def read(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return list(csv.DictReader(fh))


def fnum(r, k):
    try:
        v = float(r[k])
        return v if np.isfinite(v) else None
    except (TypeError, ValueError, KeyError):
        return None


def write_csv(name, rows, keys):
    with open(os.path.join(RES, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  wrote results/{name}  rows={len(rows)}")


def methods_table(split):
    rows = read(f"bench_{split}.csv")
    if not rows:
        return None
    out = []
    masks = sorted({r["mask"] for r in rows})
    fracs = sorted({float(r["frac"]) for r in rows})
    meths = sorted({r["method"] for r in rows})
    for mk in masks:
        for fr in fracs:
            for me in meths:
                sub = [r for r in rows if r["mask"] == mk
                       and float(r["frac"]) == fr and r["method"] == me]
                if not sub:
                    continue
                g = lambda k: [v for v in (fnum(r, k) for r in sub) if v is not None]
                out.append(dict(
                    split=split, mask=mk, frac=fr, method=me,
                    n_frames=len(sub),
                    n_missing_px=int(sum(fnum(r, "n") for r in sub)),
                    nrmse=float(np.mean(g("nrmse"))),
                    nrmse_range=float(np.mean(g("nrmse_range"))),
                    mae=float(np.mean(g("mae"))),
                    max_error=float(np.mean(g("max_error"))),
                    grad_r=float(np.mean(g("grad_r"))),
                    dist_dist=float(np.mean(g("dist_dist"))),
                    nrmse_sem=float(np.std(g("nrmse"), ddof=1) / np.sqrt(len(sub)))
                    if len(sub) > 1 else 0.0,
                    mse=float(np.mean(g("mse"))),
                    psnr=float(np.mean(g("psnr"))),
                    ssim=float(np.mean(g("ssim"))),
                    r=float(np.mean(g("r")))))
    write_csv(f"table_methods_{split}.csv", out,
              ["split", "mask", "frac", "method", "n_frames", "n_missing_px",
               "nrmse", "nrmse_sem", "mse", "psnr", "ssim", "r", "nrmse_range",
               "mae", "max_error", "grad_r", "dist_dist"])
    return out


def headline(split, table):
    """Gated Kalman against the best baseline, per mask type, pooled over
    fractions and per fraction."""
    ours = "kalman_gated3_bih"
    baselines = ["row_interp", "biharmonic", "prev_affine", "gp_rows",
                 "spatial_fill"]
    out = []
    for mk in sorted({t["mask"] for t in table}):  # noqa
        for fr in sorted({t["frac"] for t in table if t["mask"] == mk}):
            sel = [t for t in table if t["mask"] == mk and t["frac"] == fr]
            o = next((t for t in sel if t["method"] == ours), None)
            bs = [t for t in sel if t["method"] in baselines]
            if o is None or not bs:
                continue
            b = min(bs, key=lambda t: t["nrmse"])
            out.append(dict(split=split, mask=mk, frac=fr,
                            n_frames=o["n_frames"], n_missing_px=o["n_missing_px"],
                            ours_nrmse=o["nrmse"], ours_psnr=o["psnr"],
                            ours_ssim=o["ssim"], ours_r=o["r"],
                            best_baseline=b["method"], base_nrmse=b["nrmse"],
                            base_psnr=b["psnr"], base_ssim=b["ssim"],
                            pct_better=100 * (1 - o["nrmse"] / b["nrmse"])))
    write_csv(f"table_headline_{split}.csv", out,
              ["split", "mask", "frac", "n_frames", "n_missing_px", "ours_nrmse",
               "ours_psnr", "ours_ssim", "ours_r", "best_baseline", "base_nrmse",
               "base_psnr", "base_ssim", "pct_better"])
    return out


def calib_table(split):
    rows = read(f"calib_{split}.csv")
    if not rows:
        return None
    out = []
    for stratum in sorted({r["stratum"] for r in rows}):
        for mk in sorted({r["mask"] for r in rows}) + ["ALL"]:
            sub = [r for r in rows if r["stratum"] == stratum
                   and (mk == "ALL" or r["mask"] == mk)]
            if not sub:
                continue
            rec = dict(split=split, stratum=stratum, mask=mk, n_cells=len(sub),
                       n_px=int(sum(fnum(r, "n") for r in sub)))
            errs = []
            for lv in LEVELS:
                c = 100 * float(np.mean([fnum(r, f"cov{lv}") for r in sub]))
                rec[f"cov{lv}"] = c
                errs.append(abs(c - lv))
            rec["mean_abs_calib_error_pp"] = float(np.mean(errs))
            uu = [fnum(r, "unc_err_r") for r in sub]
            rec["unc_err_r"] = float(np.mean([v for v in uu if v is not None
                                              and np.isfinite(v)] or [float("nan")]))
            cg = [v for v in (fnum(r, "cov90_gauss") for r in sub)
                  if v is not None]
            rec["cov90_gauss"] = 100 * float(np.mean(cg)) if cg else float("nan")
            out.append(rec)
    write_csv(f"table_calibration_{split}.csv", out,
              ["split", "stratum", "mask", "n_cells", "n_px"] +
              [f"cov{lv}" for lv in LEVELS] +
              ["mean_abs_calib_error_pp", "unc_err_r", "cov90_gauss"])
    return out


def scanpred_table(split):
    rows = read(f"scanpred_{split}.csv")
    if not rows:
        return None
    out = []
    budgets = sorted({float(r["budget"]) for r in rows})
    strats = sorted({r["strategy"] for r in rows})
    base = {}
    for b in budgets:
        sub = [r for r in rows if float(r["budget"]) == b and r["strategy"] == "regular"]
        base[b] = float(np.mean([fnum(r, "nrmse") for r in sub]))
    for b in budgets:
        for st in strats:
            sub = [r for r in rows if float(r["budget"]) == b and r["strategy"] == st]
            if not sub:
                continue
            v = [fnum(r, "nrmse") for r in sub]
            out.append(dict(split=split, budget=b, strategy=st, n_frames=len(sub),
                            n_missing_px=int(sum(fnum(r, "n") for r in sub)),
                            nrmse=float(np.mean(v)),
                            nrmse_sem=float(np.std(v, ddof=1) / np.sqrt(len(v))),
                            psnr=float(np.mean([v for v in (fnum(r, "psnr") for r in sub)
                                                if v is not None and np.isfinite(v)] or [float("nan")])),
                            ssim=float(np.mean([fnum(r, "ssim") for r in sub])),
                            r=float(np.mean([v for v in (fnum(r, "r") for r in sub)
                                             if v is not None] or [float("nan")])),
                            pct_vs_regular=100 * (np.mean(v) / base[b] - 1),
                            mean_gate_w=float(np.mean([fnum(r, "gate_w") for r in sub]))))
    write_csv(f"table_scanpred_{split}.csv", out,
              ["split", "budget", "strategy", "n_frames", "n_missing_px", "nrmse",
               "nrmse_sem", "psnr", "ssim", "r", "pct_vs_regular", "mean_gate_w"])
    return out


def tiff_table():
    rows = read("bench_tiff.csv")
    if not rows:
        return None
    out = []
    for mk in sorted({r["mask"] for r in rows}):
        for fr in sorted({float(r["frac"]) for r in rows}):
            for me in sorted({r["method"] for r in rows}):
                sub = [r for r in rows if r["mask"] == mk
                       and float(r["frac"]) == fr and r["method"] == me]
                if not sub:
                    continue
                out.append(dict(mask=mk, frac=fr, method=me, n_frames=len(sub),
                                nrmse=float(np.mean([fnum(r, "nrmse") for r in sub])),
                                psnr=float(np.mean([fnum(r, "psnr") for r in sub])),
                                ssim=float(np.mean([fnum(r, "ssim") for r in sub]))))
    write_csv("table_tiff.csv", out,
              ["mask", "frac", "method", "n_frames", "nrmse", "psnr", "ssim"])
    return out


def main():
    key = {}
    for split in ["dev", "held"]:
        t = methods_table(split)
        if t:
            h = headline(split, t)
            key[f"headline_{split}"] = h
        calib_table(split)
        scanpred_table(split)
    tiff_table()

    # one small JSON with the numbers the text quotes most
    hh = read("table_headline_held.csv")
    cc = read("table_calibration_held.csv")
    ss = read("table_scanpred_held.csv")
    summary = {}
    if hh:
        pooled = {}
        for r in hh:
            pooled.setdefault(r["mask"], []).append(float(r["pct_better"]))
        summary["pct_better_by_mask"] = {k: float(np.mean(v)) for k, v in pooled.items()}
        summary["pct_better_all"] = float(np.mean([float(r["pct_better"]) for r in hh]))
        summary["n_frames_per_cell"] = int(hh[0]["n_frames"])
        summary["total_missing_px_scored"] = int(sum(int(r["n_missing_px"]) for r in hh))
    if cc:
        for r in cc:
            if r["mask"] == "ALL":
                summary[f"calib_{r['stratum']}"] = {
                    f"cov{lv}": float(r[f"cov{lv}"]) for lv in LEVELS}
                summary[f"calib_{r['stratum']}"]["mean_abs_error_pp"] = \
                    float(r["mean_abs_calib_error_pp"])
                summary[f"calib_{r['stratum']}"]["n_px"] = int(r["n_px"])
    if ss:
        summary["scanpred"] = {
            f"{r['strategy']}@{r['budget']}": dict(nrmse=float(r["nrmse"]),
                                                   pct_vs_regular=float(r["pct_vs_regular"]))
            for r in ss}
    with open(os.path.join(RES, "key_numbers.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("  wrote results/key_numbers.json")


if __name__ == "__main__":
    main()
