"""Task 1: set the cascade features of experiment and theory side by side.

For every fitted real map (results/task3/maps_<dataset>_<panel>.npz: the data on the fitted filling axis and the
best IPT cascade on the same axes) and for the CT-QMC reference against the IPT cascade at the same point, the
spectral peak is tracked column by column (cascade_hunt.real.ridge) and summarised per integer interval
(cascade_hunt.real.interval_features):
  - pinned share: how much of the interval the peak sits within 4 meV of the Fermi level,
  - pinned-window width in filling (longest run per interval; the window ends at the reset),
  - branch energy: |peak energy| just after the reset.

Writes results/task1/compare.csv (one row per map and source) and results/task1/features.json (per interval).

    python scripts/task1_compare.py
"""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cascade_hunt.real import interval_features, ridge  # noqa: E402

MAPS = [  # label, file, what the first array is, what the second is
    ("Wong 2020, Fig. 1c (device A, AA)", "maps_wong2020_fig1c_low_res.npz", "data", "best IPT"),
    ("Wong 2020, Fig. 1c high-res (device A, AA)", "maps_wong2020_fig1c_high_res.npz", "data", "best IPT"),
    ("Oh 2021, Fig. 1c (device A, AA)", "maps_oh2021_fig1c.npz", "data", "best IPT"),
    ("Wong 2020, Fig. 3a (device B, AB)", "maps_wong2020_fig3a.npz", "data", "best IPT"),
    ("Choi 2021, Fig. 4a (AB)", "maps_choi2021natphys_fig4a.npz", "data", "best IPT"),
    ("CT-QMC reference (θ 1.05°, ε 6)", "maps_qmc_vs_th1.06_xi10_eps6.npz", "CT-QMC", "IPT at the same point"),
]


def summarise(nu, bias, M):
    rows = interval_features(nu, ridge(M, bias))
    side = lambda neg: [r["pinned_fraction"] for r in rows if r["interval"].startswith("-") == neg]
    widths = [r["pin_end"] - r["pin_start"] for r in rows if r["pin_start"] is not None]
    branch = [abs(r["branch_energy_meV"]) for r in rows if r["branch_energy_meV"] is not None]
    return dict(pinned_share_holes=round(float(np.mean(side(True))), 2) if side(True) else None,
                pinned_share_electrons=round(float(np.mean(side(False))), 2) if side(False) else None,
                n_windows=len(widths), median_window_width_nu=round(float(np.median(widths)), 2) if widths else None,
                median_branch_energy_meV=round(float(np.median(branch)), 1) if branch else None), rows


def main():
    src, out = ROOT / "results/task3", ROOT / "results/task1"
    out.mkdir(parents=True, exist_ok=True)
    table, per_interval = [], {}
    for label, fn, a_name, b_name in MAPS:
        if not (src / fn).exists():
            continue
        z = np.load(src / fn)
        for name, key in ((a_name, "data"), (b_name, "ipt")):
            s, rows = summarise(z["nu"], z["bias"], z[key])
            table.append(dict(map=label, source=name, **s))
            per_interval[f"{label} | {name}"] = rows
    with open(out / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)
    (out / "features.json").write_text(json.dumps(per_interval, indent=1))
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
