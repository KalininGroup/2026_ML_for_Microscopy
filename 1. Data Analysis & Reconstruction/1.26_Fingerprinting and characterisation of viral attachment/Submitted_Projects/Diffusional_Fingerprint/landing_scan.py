"""Does the fingerprint sharpen if only landing particles are used?

Motivation, from the measurement rather than from the result. A track whose
particle was already on the surface when recording started ("resident") has a
single-frame MSD of 10^-2.9 to 10^-2.4 um^2, at or BELOW this dataset's own
localisation-noise floor (sigma = 38-130 nm, i.e. 10^-2.2 to 10^-1.2). Its motion
is not slow, it is unresolved. Such tracks carry no attachment dynamics, and their
share is condition-dependent (Wuhan wells hold 1.5-2x as many as Omicron wells),
so they both dilute the descriptors and tilt the comparison.

The study is about initial attachment, so the defensible population is the
particles whose attachment was actually observed. This script reruns the whole
comparison layer on three populations and reports them side by side:

  all              every QC-passed track, DC-MSS "All" segmentation (as shipped)
  landing_allseg   landing tracks only, still the "All" segmentation
  landing_landseg  the dataset's own "Land" segmentation (DC-MSS recomputed on
                   the landing subset). Boundaries are identical to "All", but
                   6.8 % of class_final labels differ, so the state-derived
                   descriptors are not interchangeable; the coordinate ones are.

Both verdicts are reported for every contrast x descriptor pair:

  robust_full   the shipped criterion, over all eight windows
  robust_band   the same criterion over the usable band only (W <= 80). Above
                that, retention collapses unevenly (at W = 150 Calu-3 Wuhan keeps
                23 % of its tracks against 7 % for NL63-inactive) so the
                conditions are no longer compared on comparable populations, and
                the well-to-well SD itself inflates as per-well counts fall. The
                band is fixed by those design facts, not by any contrast.

The NL63 +- UV contrasts are the guard: if restricting the population merely
inflated everything, they would move too.

    python landing_scan.py

Writes out/landing_scan.csv and out/landing_verdict.csv.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
import sarsfp  # noqa: E402

warnings.filterwarnings("ignore")
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
ROOT = HERE.parent

WINDOWS = (15, 20, 30, 40, 60, 80, 100, 150)
BAND_MAX = 80
CALU = "Calu-3"
FEATS = (analyze.OCC_FEATS + analyze.COORD_FEATS +
         ["switch_rate_pooled_s", "frac_multistate"])

# (label, condition a, condition b, restrict-to-cell-line, by-columns, is_virus)
CONTRASTS = [
    ("Omicron vs Wuhan (Calu-3)", f"{CALU} / Omicron BA.1", f"{CALU} / Wuhan",
     CALU, ("experiment",), True),
    ("NL63 active vs inactive (Calu-3)", f"{CALU} / NL63 active",
     f"{CALU} / NL63 inactive", CALU, ("experiment",), True),
    ("NL63 active vs inactive (LLC)", "LLC / NL63 active",
     "LLC / NL63 inactive", "LLC", ("experiment",), True),
    ("LLC vs Calu-3 (Wuhan)", "LLC / Wuhan", f"{CALU} / Wuhan",
     None, ("variant",), False),
]

POPULATIONS = [("all", "All", False),
               ("landing_allseg", "All", True),
               ("landing_landseg", "Land", False)]   # "Land" holds only landing tracks


def scan() -> pd.DataFrame:
    land_flag = sarsfp.load(ROOT).tracks.set_index("track_id")["in_land_analysis"]
    rows = []
    for pop, analysis, filter_landing in POPULATIONS:
        for W in WINDOWS:
            f = HERE / "data" / f"spotfp_W{W}.parquet"
            if not f.exists():
                print(f"  {pop} W={W}: no {f.name}, skipping "
                      "(run build_windows.py)")
                continue
            m, tr = analyze.track_table(W, root=ROOT, analysis=analysis)
            if filter_landing:
                keep = m["track_id"].map(land_flag).fillna(False)
                m = m[keep]
                tr = tr[tr["track_id"].map(land_flag).fillna(False)]
            w = analyze.well_table(m, tr)
            print(f"  {pop:<16} W={W:<4} {len(m):>6,} tracks  "
                  f"{w.well_id.nunique()} wells", flush=True)
            for label, a, b, cell, by, is_virus in CONTRASTS:
                sub = w if cell is None else w[w.cell_line == cell]
                c = analyze.paired_contrast(sub, FEATS, a, b, by=by)
                if c.empty:
                    continue
                c.insert(0, "window", W)
                c.insert(0, "contrast", label)
                c.insert(0, "population", pop)
                c["is_virus_contrast"] = is_virus
                rows.append(c)
    return pd.concat(rows, ignore_index=True)


def verdict(con: pd.DataFrame) -> pd.DataFrame:
    """Per population x contrast x descriptor, over the full grid and the band."""
    rows = []
    for (pop, label, feat), g in con.groupby(["population", "contrast", "feature"]):
        g = g.dropna(subset=["mean_diff"])
        if g.empty:
            continue
        rec = dict(population=pop, contrast=label, feature=feat,
                   is_virus_contrast=bool(g["is_virus_contrast"].iloc[0]))
        for tag, sub in (("full", g), ("band", g[g.window <= BAND_MAX])):
            if sub.empty:
                rec[f"robust_{tag}"] = False
                continue
            signs = set(np.sign(sub["mean_diff"].to_numpy())) - {0.0}
            rec[f"n_windows_{tag}"] = len(sub)
            rec[f"sign_stable_{tag}"] = bool(len(signs) == 1)
            rec[f"days_agree_{tag}"] = bool(sub["same_sign"].all())
            rec[f"over_1sd_{tag}"] = bool((sub["diff_over_noise"] > 1).all())
            rec[f"median_effect_sd_{tag}"] = float(sub["diff_over_noise"].median())
            rec[f"robust_{tag}"] = bool(rec[f"sign_stable_{tag}"] and
                                        rec[f"days_agree_{tag}"] and
                                        rec[f"over_1sd_{tag}"])
        rows.append(rec)
    return pd.DataFrame(rows)


def report(v: pd.DataFrame):
    vir = v[v.is_virus_contrast]
    print("\n=== virus-comparison pairs that survive "
          "(3 contrasts x 15 descriptors = 45) ===")
    tab = (vir.groupby("population")[["robust_full", "robust_band"]].sum()
           .join(vir.groupby("population").size().rename("n_pairs")))
    print(tab.reindex([p for p, _, _ in POPULATIONS]).to_string())

    print("\n=== which ones, in the usable band ===")
    hit = vir[vir.robust_band]
    if hit.empty:
        print("  none")
    else:
        print(hit[["population", "contrast", "feature", "median_effect_sd_band"]]
              .sort_values(["population", "median_effect_sd_band"],
                           ascending=[True, False]).round(2).to_string(index=False))

    print("\n=== guard: the NL63 +- UV control must not move ===")
    nl = vir[vir.contrast.str.startswith("NL63")]
    print(nl.groupby("population")[["robust_full", "robust_band"]].sum()
          .reindex([p for p, _, _ in POPULATIONS]).to_string())

    print("\n=== cell-line contrast (confounded with day, reported separately) ===")
    cl = v[~v.is_virus_contrast]
    print(cl.groupby("population")[["robust_full", "robust_band"]].sum()
          .reindex([p for p, _, _ in POPULATIONS]).to_string())


def main():
    print("scanning populations x windows ...")
    con = scan()
    con.to_csv(OUT / "landing_scan.csv", index=False)
    v = verdict(con)
    v.to_csv(OUT / "landing_verdict.csv", index=False)
    report(v)
    print(f"\ndone -> {OUT}")
    return con, v


if __name__ == "__main__":
    main()
