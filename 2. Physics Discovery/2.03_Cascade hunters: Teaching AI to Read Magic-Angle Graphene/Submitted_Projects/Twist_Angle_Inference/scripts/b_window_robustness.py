"""B: does "real pinned windows are wider than IPT's" survive a different map cleaning? (log B-19)

    python scripts/b_window_robustness.py --matches <c_real_matches_40mV.csv>

Same comparisons as B-13 (whole IPT grid) and B-17 (each panel's best match, authors' axes),
run twice: with prepare_real (row median + 6 mV high-pass) and with prepare_curvature
(-d2/dE2, 2 mV smoothing). The two share only the crop. Theory goes through the same cleaning
as the data in each run. Deterministic.
"""
import argparse, csv
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from cascade_hunters.io import gate_to_nu
from ch_team.interfaces import AxisFit
from ch_team.simulate import GRID, MAX_NU_GAP
from ch_team.features import features, prepare_real, prepare_curvature

PANELS = [("wong2020", "fig1c_low_res"), ("oh2021", "fig1c"), ("choi2021natphys", "fig4a")]
PREP = {"prepare_real": prepare_real, "prepare_curvature": prepare_curvature}
MATCH = 0.3


def render(name):
    pe = make_pseudo(ch.load_theory(name), nuisance_off(), Grid.like(GRID),
                     np.random.default_rng(0), max_nu_gap=MAX_NU_GAP, noise=False)
    return pe["didv"], pe["bias"], AxisFit().nu(pe["gate"])


def widths(f):
    return [w["width"] for w in f.parts["pinned_windows"]]


def matched_width_diff(fd, ft):
    a, b = fd.parts["pinned_windows"], ft.parts["pinned_windows"]
    cand = sorted((abs(x["center_nu"] - y["center_nu"]), i, k) for i, x in enumerate(a)
                  for k, y in enumerate(b) if abs(x["center_nu"] - y["center_nu"]) <= MATCH)
    ua, ub, d = set(), set(), []
    for _, i, k in cand:
        if i not in ua and k not in ub:
            ua.add(i); ub.add(k); d.append(a[i]["width"] - b[k]["width"])
    return d, len(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", required=True)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.matches)) if r["mode"] == "pinned" and r["dataset"] != "zhang2026"]
    theory = {r["name"]: render(r["name"]) for r in ch.theory_index()}

    for pname, prep in PREP.items():
        print(f"===== {pname}")
        ipt = np.concatenate([widths(features(*prep(*m))) for m in theory.values()])
        print(f"  IPT grid: median window width {np.median(ipt):.2f} (5-95% {np.percentile(ipt, 5):.2f}-"
              f"{np.percentile(ipt, 95):.2f}, n={len(ipt)})")
        for ds, p in PANELS:
            x = ch.load_experiment(ds, p)
            w = widths(features(*prep(x["didv"], x["bias"], gate_to_nu(x["gate"], x["panel_meta"]))))
            print(f"  {ds}/{p}: median {np.median(w) if w else float('nan'):.2f} (n={len(w)})")
        print("  best match (authors' axes), median width data - theory:")
        for r in rows:
            x = ch.load_experiment(r["dataset"], r["panel"])
            nu = gate_to_nu(x["gate"], V_cnp=float(r["v_cnp_nom"]), dV_per_nu=float(r["dv_per_nu_nom"]))
            d, n = matched_width_diff(features(*prep(x["didv"], x["bias"], nu)),
                                      features(*prep(*theory[r["cascade"]])))
            print(f"    {r['dataset']}/{r['panel']:15s} {np.median(d) if d else float('nan'):+.2f} ({len(d)}/{n} matched)")


if __name__ == "__main__":
    main()
