"""Tests of the pre-registered predictions, on mystery-A and the fitted profile.

    python -m calib37.checks       # -> results/checks.json
"""
import json
import math

import numpy as np

from . import estimate as E
from . import pixels as PX
from . import run as R
from . import twin as T

TOL = R.SCORE.TOL


def main():
    data = T.load_mystery()
    fit = json.loads((R.RES / "mystery-A.fit.json").read_text())
    prof = {**T.base_profile(), **json.loads((R.RES / "mystery-A.profile.json").read_text())}
    out = {}
    D = fit["tem"]["focal_spread_A"]

    # 1. Cc and dE: the same focal spread gives the same images, and the deviance is flat along the curve
    ridge = []
    for dE in (0.3, 0.5, 0.7, 0.9, 1.2):
        Cc = D / E.focal_spread(1.0, dE)
        sims = T.sim_tem({**prof, "Cc": Cc, "dE": dE})
        dev = sum(PX.deviance(d, s) for d, s in zip(data["series"], sims))
        ridge.append(dict(dE=dE, Cc=Cc, deviance=dev, in_range=1.0 <= Cc <= 3.0))
    ref = T.sim_tem({**prof, "Cc": ridge[0]["Cc"], "dE": ridge[0]["dE"]})
    alt = T.sim_tem({**prof, "Cc": ridge[-1]["Cc"], "dE": ridge[-1]["dE"]})
    across = []
    for f in (0.9, 0.95, 1.0, 1.05, 1.1):
        sims = T.sim_tem({**prof, "Cc": prof["Cc"] * f})
        across.append(dict(Cc_factor=f, focal_spread_A=E.focal_spread(prof["Cc"] * f, prof["dE"]),
                           deviance=sum(PX.deviance(d, s) for d, s in zip(data["series"], sims))))
    out["cc_de"] = dict(ridge=ridge, across=across, max_abs_image_difference_same_D=float(np.abs(ref - alt).max()))

    # 3. magCal reaches the TEM images: find it from the focal series alone (a fresh TEM-view process for every value,
    #    see twin._same_magnification), and compare with the first, STEM-only estimate
    scan = []
    for m in np.linspace(prof["magCal"] - 6e-5, prof["magCal"] + 6e-5, 7):
        sims = T.sim_tem({**prof, "magCal": float(m)})
        scan.append((float(m), sum(PX.deviance(d, s) for d, s in zip(data["series"], sims))))
    x, y = np.array(scan).T
    c = np.polyfit(x - prof["magCal"], y, 2)
    m_tem = prof["magCal"] - c[1] / (2 * c[0])
    steps = fit.get("magnification_steps") or [{}]
    out["magcal_from_tem"] = dict(scan=scan, magCal_tem=float(m_tem), sd=float(math.sqrt(2 / (2 * c[0]))),
                                  magCal_final=prof["magCal"], sd_final=fit["sd"]["magCal"], magCal_stem_first=steps[0].get("start"))

    # 4. thickness does not change the twin's HAADF image
    th = {}
    for t in (5, 15, 40):
        T.tem().set_profile({**prof, "corrector": True})
        T.tem().set(mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5, detector="haadf", convergence_mrad=22, defocus_nm=0,
                    thickness_nm=t)
        th[t] = np.array(T.tem().acquire().arrays["image"], float)
    out["haadf_thickness"] = dict(max_rel_difference_5_vs_40nm=float(np.abs(th[5] - th[40]).max() / th[15].max()),
                                  mean_ratio_40_over_5=float(th[40].mean() / th[5].mean()))

    # 5. which acquisition sees which parameter: chi-square of a one-tolerance change, noise as in the data
    def chi2(a, b):
        la = a / a.mean() * T.COUNTS
        lb = b / b.mean() * T.COUNTS
        return float(np.sum((lb - la) ** 2 / np.clip(la, 1, None)))
    base_sims = dict(tem=T.sim_tem(prof), diffraction=T.sim_diffraction(prof), stem=T.sim_stem(prof))
    vis, direction = {}, {}
    for k in T.FIT:
        step = TOL[k]
        p2 = {**prof, k: prof[k] + step}
        s = dict(tem=T.sim_tem(p2), diffraction=T.sim_diffraction(p2), stem=T.sim_stem(p2))
        vis[k] = {b: (sum(chi2(x, y) for x, y in zip(base_sims[b], s[b])) if b == "tem" else chi2(base_sims[b], s[b])) for b in s}
        direction[k] = (s["tem"] - base_sims["tem"]).ravel()
    a, b = direction["Cc"], direction["dE"]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) if np.linalg.norm(a) and np.linalg.norm(b) else None
    out["visibility"] = dict(chi2_one_tolerance=vis, cos_tem_change_Cc_vs_dE=cos)
    (R.RES / "checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "visibility"}, indent=1)[:3000])
    print("cos(Cc, dE) =", cos)
    for k, v in vis.items():
        print(f"{k:>11}", {b: f"{x:.3g}" for b, x in v.items()})


if __name__ == "__main__":
    main()
