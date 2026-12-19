"""B: does column density explain the missing resets on real maps? (log B-14)

    python scripts/b_real_column_test.py

Bins each prepared real map along nu to 300 / 150 / 76 columns (mean of columns per bin) and
reruns find_resets; also prints the three largest up-steps of the tracked band. Deterministic.
"""
import numpy as np
import cascade_hunters as ch
from cascade_hunters.io import gate_to_nu
from ch_team.features import prepare_real, find_resets, band_energy_per_column

PANELS = [("wong2020", "fig1c_low_res"), ("oh2021", "fig1c"), ("choi2021natphys", "fig4a")]


def binned(d, nu, n):
    edges = np.linspace(nu.min(), nu.max(), n + 1)
    k = np.clip(np.digitize(nu, edges) - 1, 0, n - 1)
    keep = [i for i in range(n) if np.any(k == i)]
    return np.stack([d[:, k == i].mean(axis=1) for i in keep], 1), np.array([nu[k == i].mean() for i in keep])


for ds, p in PANELS:
    x = ch.load_experiment(ds, p)
    d, b, nu = prepare_real(x["didv"], x["bias"], gate_to_nu(x["gate"], x["panel_meta"]))
    print(f"== {ds}/{p}: native {len(nu)} cols, dnu {np.median(np.diff(nu)):.3f}")
    for n in [None, 300, 150, 76]:
        if n is not None and n >= len(nu):
            continue
        dd, nn = (d, nu) if n is None else binned(d, nu, n)
        big = np.sort(np.diff(band_energy_per_column(dd, b)))[-3:]
        r = [round(float(z["nu"]), 2) for z in find_resets(dd, b, nn)]
        print(f"   {len(nn):4d} cols: resets {r}   largest up-steps {np.round(big, 1).tolist()} mV")
