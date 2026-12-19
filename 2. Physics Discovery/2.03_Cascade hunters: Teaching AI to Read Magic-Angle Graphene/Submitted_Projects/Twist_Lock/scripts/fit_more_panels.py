"""Task 3, more panels: fit two more real STM maps blind, with exactly the pipeline of cascade_hunt.real.

- Wong et al. 2020, Fig. 3a: a second device (Device B: AB site, 0.2 % heterostrain, zero field).
- Wong et al. 2020, Fig. 1c, high-resolution file: a second scan of Device A (hole side only).

The authors' gate calibration is only the centre of the wide search; their twist angle is read after the fit.
Writes results/task3/task3_<dataset>_<panel>.json, maps_<dataset>_<panel>.npz and real_fits_more.csv.
The original three fits are left untouched.

    python scripts/fit_more_panels.py
"""
import csv, json, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cascade_hunt.real import (Matcher, Theory, HIGHPASS, SMOOTHS, load_panel, fit, summary, bootstrap,  # noqa: E402
                               maps_for_features, interval_features, ridge)

MORE = [  # dataset, panel, column subsampling (to ~0.05 nu per column), site, fit the two halves separately
    ("wong2020", "fig3a", 1, "AB", True),
    ("wong2020", "fig1c_high_res", 3, "AA", False),   # hole side only: no electron half to fit
]
OUT = ROOT / "results/task3"


def run(n_boot=30):
    t0 = time.time()
    models = {sm: Matcher(Theory(smooth=sm, highpass=HIGHPASS, emax=60.0), strict_range=False) for sm in SMOOTHS}
    label = models[SMOOTHS[0]].th.label
    rows = []
    for ds, panel, step, site, halves in MORE:
        d = load_panel(ds, panel, step)
        scan = {}
        for sm, M in models.items():
            sc = fit(M, d)
            scan[sm] = dict(sc=sc, best=max(v["score"] for v in sc.values()))
        sm_best = max(scan, key=lambda k: scan[k]["best"])
        M, sc = models[sm_best], scan[sm_best]["sc"]
        top = summary(sc, label, k=10)
        rep = dict(site=site, n_columns=int(d["gate"].size), theory_smoothing_meV=sm_best,
                   smoothing_scan={str(k): summary(v["sc"], label, k=3) for k, v in scan.items()}, top=top,
                   landscape=[dict(cascade=n, theta=label[n]["theta"], eps=label[n]["eps"], w0w1=label[n]["w0w1"],
                                   corr=round(sc[n]["score"], 5)) for n in M.th.names],
                   nominal_calibration=dict(V_cnp=round(d["V0"], 3), dV_per_nu=round(d["dV0"], 4)))
        if halves:
            rep["halves"] = {side: summary(fit(M, load_panel(ds, panel, step, side=side)), label, k=3)
                             for side in ("holes", "electrons")}
        b = bootstrap(M, d, [t["cascade"] for t in top], label, n_boot=n_boot)
        rep["bootstrap"] = b
        rep["twist_angle_measured"] = d["meta"].get("twist_angle_deg")
        nu, Vw, X, Y = maps_for_features(d, M.th, top[0])
        rep["features"] = dict(data=interval_features(nu, ridge(X, Vw)), ipt_best=interval_features(nu, ridge(Y, Vw)))
        (OUT / f"task3_{ds}_{panel}.json").write_text(json.dumps(rep, indent=1))
        import numpy as np
        np.savez_compressed(OUT / f"maps_{ds}_{panel}.npz", nu=nu, bias=Vw, data=X, ipt=Y)

        w_mode, w_n = Counter(str(p[2]) for p in b["picks"]).most_common(1)[0]
        t = top[0]
        rows.append(dict(dataset=ds, panel=panel, site=site, theta=t["theta"], eps=t["eps"], w0w1=t["w0w1"],
                         theta_boot_mean=round(b["theta_mean"], 3), theta_sigma=round(b["theta_sd"], 3),
                         eps_boot_mean=round(b["eps_mean"], 2), eps_sigma=round(b["eps_sd"], 2),
                         w0w1_boot_share=f"{w_mode}: {w_n}/{len(b['picks'])}", corr=t["corr"],
                         theory_broadening_meV=sm_best,
                         fitted_gate_map=f"V_cnp {t['gate'][0]:.2f} V, {t['gate'][1]:.3f} V/nu, c_nl {t['gate'][2]:+.3f}",
                         fitted_bias_shift=f"dE0 {t['shift'][0]:+.1f} meV, gamma {t['shift'][1]:+.2f} meV/nu",
                         twist_angle_reported=rep["twist_angle_measured"]))
        print(ds, panel, "smooth", sm_best, "top", t["cascade"], t["corr"], "boot theta",
              round(b["theta_mean"], 3), "+-", round(b["theta_sd"], 3), "reported", rep["twist_angle_measured"],
              round(time.time() - t0), "s", file=sys.stderr, flush=True)
        with open(OUT / "real_fits_more.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    run()
