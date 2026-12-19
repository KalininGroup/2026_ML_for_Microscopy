"""B: which cascade features does C's best match miss? Residuals per real panel (log B-16).

    python scripts/b_fit_residuals.py --matches <path to c_real_matches.csv> --out docs/b_fit_residuals.csv

For every 'pinned' row of C's table (c/inference: docs/c_real_matches.csv):
  data    real map -> axes -> prepare_real -> features()
  theory  C's best-match cascade, rendered undistorted -> prepare_real -> features()
Both sides use the identical extraction (B-13). Two axis choices for the data, as C suggested:
  fitted   nu = AxisFit(v_cnp, dv_per_nu, c_nl).nu(gate); each column de-shifted onto
           E = bias - de0 - gamma_tip * nu (what the fit saw)
  authors  nu from (v_cnp_nom, dv_per_nu_nom), no bias shift (no gamma_tip tilt artefacts)
Residuals are data minus theory, over features matched by nearest position within MATCH in nu:
  pinned windows: median width difference, median centre shift
  resets:         median position shift (+ = data later in nu), median |shift|
  branch energies at matched resets: median top / bottom difference (mV)
Counts of matched and unmatched features are reported alongside every residual.
"""
import argparse, csv
from pathlib import Path
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from cascade_hunters.io import gate_to_nu
from ch_team.interfaces import AxisFit
from ch_team.simulate import GRID, MAX_NU_GAP
from ch_team.features import features, prepare_real

MATCH = 0.3


def data_map(row, mode):
    x = ch.load_experiment(row["dataset"], row["panel"])
    d, b, g = np.asarray(x["didv"], float), np.asarray(x["bias"], float), np.asarray(x["gate"], float)
    if mode == "authors":
        nu = gate_to_nu(g, V_cnp=float(row["v_cnp_nom"]), dV_per_nu=float(row["dv_per_nu_nom"]))
        return prepare_real(d, b, nu)
    ax = AxisFit(v_cnp=float(row["v_cnp"]), dv_per_nu=float(row["dv_per_nu"]), c_nl=float(row["c_nl"]))
    nu = ax.nu(g)
    de0, gam = float(row["de0"]), float(row["gamma_tip"])
    o = np.argsort(b)
    shifted = np.stack([np.interp(b, b[o] - de0 - gam * nu[j], d[o, j], left=np.nan, right=np.nan)
                        for j in range(d.shape[1])], 1)
    shifted = np.nan_to_num(shifted, nan=np.nanmedian(shifted))
    return prepare_real(shifted, b, nu)


def theory_map(name):
    pe = make_pseudo(ch.load_theory(name), nuisance_off(), Grid.like(GRID),
                     np.random.default_rng(0), max_nu_gap=MAX_NU_GAP, noise=False)
    return prepare_real(pe["didv"], pe["bias"], AxisFit().nu(pe["gate"]))


def pairs(a, b, key):
    """match each item of a to the nearest item of b by key, within MATCH; one-to-one, nearest first."""
    cand = sorted(((abs(x[key] - y[key]), i, k) for i, x in enumerate(a) for k, y in enumerate(b)
                   if abs(x[key] - y[key]) <= MATCH))
    used_a, used_b, out = set(), set(), []
    for _, i, k in cand:
        if i not in used_a and k not in used_b:
            used_a.add(i); used_b.add(k); out.append((a[i], b[k]))
    return out


def med(v):
    v = [x for x in v if np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def residuals(fd, ft):
    wd, wt = fd.parts["pinned_windows"], ft.parts["pinned_windows"]
    rd, rt = fd.parts["resets"], ft.parts["resets"]
    pw, pr = pairs(wd, wt, "center_nu"), pairs(rd, rt, "nu")
    return dict(
        win_data=len(wd), win_theory=len(wt), win_matched=len(pw),
        win_width_diff=med([a["width"] - b["width"] for a, b in pw]),
        win_centre_shift=med([a["center_nu"] - b["center_nu"] for a, b in pw]),
        win_width_data_median=med([a["width"] for a in wd]), win_width_theory_median=med([b["width"] for b in wt]),
        reset_data=len(rd), reset_theory=len(rt), reset_matched=len(pr),
        reset_shift=med([a["nu"] - b["nu"] for a, b in pr]),
        reset_abs_shift=med([abs(a["nu"] - b["nu"]) for a, b in pr]),
        top_diff_mV=med([a["top_mV"] - b["top_mV"] for a, b in pr]),
        bottom_diff_mV=med([a["bottom_mV"] - b["bottom_mV"] for a, b in pr]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", required=True)
    ap.add_argument("--out", default="docs/b_fit_residuals.csv")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.matches)) if r["mode"] == "pinned"]
    out = []
    for r in rows:
        ft = features(*theory_map(r["cascade"]))
        for mode in ("fitted", "authors"):
            try:
                res = residuals(features(*data_map(r, mode)), ft)
            except Exception as e:                       # e.g. a panel that is not a dI/dV map
                print(f"{r['dataset']}/{r['panel']} {mode}: skipped ({type(e).__name__}: {e})")
                continue
            out.append(dict(dataset=r["dataset"], panel=r["panel"], cascade=r["cascade"], axes=mode,
                            **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}))
            o = out[-1]
            print(f"{r['dataset']}/{r['panel']:15s} {mode:7s} windows {o['win_matched']}/{o['win_data']} matched, "
                  f"width data-theory {o['win_width_diff']:+.2f} | resets {o['reset_matched']}/{o['reset_data']}, "
                  f"shift {o['reset_shift']:+.2f} | top {o['top_diff_mV']:+.1f} bottom {o['bottom_diff_mV']:+.1f} mV")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
