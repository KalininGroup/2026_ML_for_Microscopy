"""Robustness of the pinned-window comparison: the same features with a 10 meV high-pass applied to data and theory alike.

    python scripts/feature_check.py   (reads results/real.json, writes results/features_highpass.json)
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cascade_hunters.io import load_theory
from court.real import load_panel, theory_frame_data, theory_frame_model, cascade_features
from court.qmc import load_qmc

E = np.round(np.arange(-40.0, 40.01, 0.25), 2)


def hp(M, w=10.0):
    return M - gaussian_filter1d(M, w / (E[1] - E[0]), axis=0)


def main():
    R = json.load(open(ROOT / "results" / "real.json"))
    qmc = {k: load_qmc(k) for k in ("qmc_unstrained", "qmc_strained")}
    out = []
    for r in R["panels"]:
        panel = load_panel(r["dataset"], r["panel"])
        nu, fit = np.array(r["nu_fit"]), r["fit"]
        shifts = fit["dE0"] + fit["gamma"] * nu
        maps = dict(data=theory_frame_data(panel, shifts, E),
                    ipt=theory_frame_model(load_theory(fit["best"]["name"]), fit["variant"], nu, E))
        for k, c in qmc.items():
            maps[k] = theory_frame_model(c, r["qmc_fit"][k]["variant"], nu, E)
        res = {k: cascade_features(hp(M), E, nu)["pinned_fraction"] for k, M in maps.items()}
        out.append(dict(dataset=r["dataset"], panel=r["panel"], pinned_fraction_highpass=res))
        print(r["panel"], {k: {s: (None if v is None else round(v, 2)) for s, v in d.items()} for k, d in res.items()})
    (ROOT / "results" / "features_highpass.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
