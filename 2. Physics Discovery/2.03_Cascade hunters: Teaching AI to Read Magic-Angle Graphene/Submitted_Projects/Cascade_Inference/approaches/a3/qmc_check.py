"""Q1 (after model lock, qualitative only): apply the locked extractor to public CT-QMC cascade_plot_2.

Usage: .venv/bin/python approaches/a3/qmc_check.py REFS.npz OUT.json

CT-QMC cascade_plot_2 (Rai, Crippa et al., PRX 14, 031045 (2024)): local momentum-averaged total A(w, nu), THF model,
strain 0, T = 11.6 K, symmetric phase, nu -4..4 step 0.025, w +-250 meV step 0.5. Its (theta, eps, w0/w1) point is
not stated in the shipped README or for_ai.pdf, and the observable (total) differs from the f-projected IPT
references, so differences cannot be attributed to the solver. The map is rendered exactly like a reference
(nuisance_off, noise off, nominal 1 V gate grid, four phases) and its features are compared with the range of the 86
IPT references. Not used for fitting, selection or any A3 setting.
"""
import json
import sys
from pathlib import Path

import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import Grid, TheoryCascade, make_pseudo, nuisance_off

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from extract import ALL_FEATURES, REF_CFG, extract  # noqa: E402
from refs import PHASES  # noqa: E402
from variants import CORE_ENERGY, CORE_GEOMETRY, WEIGHT  # noqa: E402


def load_qmc():
    raw = np.loadtxt(ch.data_dir() / "theory/qmc/cascade_plot_2/aw_tot.dat")
    occ, w, a = raw[:, 0], raw[:, 1], raw[:, 2]
    nus = np.unique(np.round(occ - 12.0, 4))
    ws = np.unique(w)
    A = np.full((nus.size, ws.size), np.nan)
    A[np.searchsorted(nus, np.round(occ - 12.0, 4)), np.searchsorted(ws, w)] = a
    if not np.isfinite(A).all():
        raise ValueError("QMC grid is not rectangular")
    return TheoryCascade(ws, nus, A, np.zeros_like(A), dict(name="qmc/cascade_plot_2"))


def main(refs_path, out_path):
    refs = np.load(refs_path)
    names = list(refs["features"])
    cas = load_qmc()
    bias = Grid.like("wong2020-low").bias
    per = []
    for ph in PHASES:
        pe = make_pseudo(cas, nuisance_off(), Grid(bias, np.arange(-36.0, 36.0001, 1.0) + ph), max_nu_gap=0.151,
                         noise=False)
        f = extract(pe["bias"], pe["gate"], pe["didv"], cfg=REF_CFG)
        per.append([f[k] for k in ALL_FEATURES])
    per = np.array(per)
    ok = np.isfinite(per)
    q = np.where(ok.sum(0) >= 3, np.where(ok, per, 0).sum(0) / np.maximum(ok.sum(0), 1), np.nan)
    out = {"grid": dict(nu_min=float(cas.nu[0]), nu_max=float(cas.nu[-1]), n_nu=int(cas.nu.size),
                        w_step=float(np.diff(cas.w)[0]), w_max=float(cas.w[-1])), "features": {}}
    for k in CORE_GEOMETRY + CORE_ENERGY + WEIGHT + ["R1", "R2", "D1", "W1", "dep1", "dep2", "pinfrac", "medabsE"]:
        j = names.index(k)
        col = refs["mu"][:, j]
        v = float(q[ALL_FEATURES.index(k)])
        out["features"][k] = dict(qmc=v if np.isfinite(v) else None, ipt_min=float(np.nanmin(col)),
                                  ipt_max=float(np.nanmax(col)),
                                  inside=bool(np.isfinite(v) and np.nanmin(col) <= v <= np.nanmax(col)))
    Path(out_path).write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out["grid"]))
    for k, e in out["features"].items():
        v = "unresolved" if e["qmc"] is None else f"{e['qmc']:9.3f}"
        print(f"{k:8s} QMC {v}   IPT range [{e['ipt_min']:8.3f}, {e['ipt_max']:8.3f}]  inside={e['inside']}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
