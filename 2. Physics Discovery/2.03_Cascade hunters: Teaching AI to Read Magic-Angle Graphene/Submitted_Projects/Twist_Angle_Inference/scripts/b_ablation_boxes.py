"""B: feature boxes in raw units for C's Task 3 ablation (log B-21).

    python scripts/b_ablation_boxes.py --matches <c_real_matches_40mV.csv> --out docs/b_ablation_boxes.csv

For each STM panel in C's +-40 mV pinned table, one row per detected feature with a box in RAW
units (gate voltage V, bias mV), so C can turn it into a pixel mask with its own axes:

  window      a pinned window (B-6): gate range of the window x bias range of the tracked band
              inside it
  reset       a reset (B-5): gate range switch_nu +- RESET_HALF_NU (B-22; onset..fade spans up to
              half the map on real data) x bias range from the bottom to the top energy
  far_branch  a run of >= 2 columns where the tracked band is above +FAR mV, or below -FAR mV
              (B-21's definition; split by sign in B-22 so no box spans a jump through 0)

Each box is padded by PAD_MV in bias and half a column in gate. Detection runs on the authors'
nu (B-17: the axis choice that matched all windows) after the cleaning; nu is mapped back to gate
by interpolating the panel's own (nu, gate) pairs, so the boxes do not depend on that choice.
oh2021 is exported under both cleanings (prepare_real and prepare_curvature), per B-19 and C.
Deterministic.
"""
import argparse, csv
from pathlib import Path
import numpy as np
import cascade_hunters as ch
from cascade_hunters.io import gate_to_nu
from ch_team.features import (features, prepare_real, prepare_curvature, band_energy_per_column)

FAR, PAD_MV, RESET_HALF_NU = 15.0, 2.0, 0.25
CLEANINGS = {"prepare_real": prepare_real, "prepare_curvature": prepare_curvature}


def runs(mask):
    """(start, end) index pairs of True runs."""
    out, s = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and s is None:
            s = i
        elif not m and s is not None:
            out.append((s, i - 1)); s = None
    return out


def boxes_for(row, cleaning):
    x = ch.load_experiment(row["dataset"], row["panel"])
    gate = np.asarray(x["gate"], float)
    nu_all = gate_to_nu(gate, V_cnp=float(row["v_cnp_nom"]), dV_per_nu=float(row["dv_per_nu_nom"]))
    o = np.argsort(nu_all)
    to_gate = lambda v: float(np.interp(v, nu_all[o], gate[o]))
    d, b, nu = CLEANINGS[cleaning](x["didv"], x["bias"], nu_all)
    half = np.median(np.diff(nu)) / 2
    f = features(d, b, nu)
    e = band_energy_per_column(d, b)

    def box(kind, i, nu_lo, nu_hi, e_lo, e_hi):
        g = sorted([to_gate(nu_lo - half), to_gate(nu_hi + half)])
        return dict(dataset=row["dataset"], panel=row["panel"], cleaning=cleaning, feature=kind,
                    index=i, gate_min_V=round(g[0], 4), gate_max_V=round(g[1], 4),
                    bias_min_mV=round(e_lo - PAD_MV, 2), bias_max_mV=round(e_hi + PAD_MV, 2),
                    nu_min_authors=round(nu_lo, 3), nu_max_authors=round(nu_hi, 3))

    out = []
    for i, w in enumerate(f.parts["pinned_windows"]):
        cols = (nu >= w["start_nu"]) & (nu <= w["end_nu"])
        out.append(box("window", i, w["start_nu"], w["end_nu"], e[cols].min(), e[cols].max()))
    for i, r in enumerate(f.parts["resets"]):
        lo, hi = r["switch_nu"] - RESET_HALF_NU, r["switch_nu"] + RESET_HALF_NU
        out.append(box("reset", i, lo, hi, min(r["bottom_mV"], r["top_mV"]), max(r["bottom_mV"], r["top_mV"])))
    far = sorted([k for k in runs(e > FAR) if k[1] > k[0]] + [k for k in runs(e < -FAR) if k[1] > k[0]])
    for i, (s, t) in enumerate(far):
        out.append(box("far_branch", i, nu[s], nu[t], e[s:t + 1].min(), e[s:t + 1].max()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", required=True)
    ap.add_argument("--out", default="docs/b_ablation_boxes.csv")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.matches)) if r["mode"] == "pinned" and r["dataset"] != "zhang2026"]
    out = []
    for r in rows:
        for cl in (["prepare_real", "prepare_curvature"] if r["dataset"] == "oh2021" else ["prepare_real"]):
            bx = boxes_for(r, cl); out += bx
            n = {k: sum(z["feature"] == k for z in bx) for k in ("window", "reset", "far_branch")}
            print(f"{r['dataset']}/{r['panel']:15s} {cl:17s} windows {n['window']}, resets {n['reset']}, far branches {n['far_branch']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
    print("wrote", a.out, f"({len(out)} boxes)")


if __name__ == "__main__":
    main()
