"""Matched-window same-device test: does the best match track the device? Lab log entries 39-40.

    PYTHONPATH=src python scripts/real_matched_window.py

Every panel cropped to filling nu in [-4.0, -1.2] (Oh Fig. 1f's span on Wong Device A's calibration)
and |V_b| <= 40 mV, then fitted with C's matcher (read-only, origin/c/inference d6e6046). Pairs and
verdict rules fixed in entry 39. Oh Fig. 1f comes from scripts/fetch_external.py (never committed).
"""
import sys, importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod

ra = _load("a_realaxes", ROOT / "src" / "ch_team" / "realaxes.py")
ohb = _load("real_oh_device_b", ROOT / "scripts" / "real_oh_device_b.py")
import cascade_hunters as ch
from ch_team.inference import CascadeMatcher, NoFitError         # C's, read-only

NU_LO, NU_HI, E_MAX = -4.0, -1.2, 40.0
TOL = (0.01, 0.5)
OH_F = Path.home() / "ch-data-scout" / "oh2021_zenodo" / "fig1f"


def calibrated(ds, p):
    e = ch.load_experiment(ds, p)
    pe = {k: np.asarray(e[k]) for k in ("bias", "gate", "didv")}
    a = ra.fit_gate_axis(pe)
    if a.verdict in ("supported", "provisional"):
        return pe, a.v_cnp, a.dv_per_nu, f"A ({a.verdict})"
    g = e["panel_meta"]["gate_to_filling"]
    return pe, g.get("V_g_cnp", g.get("V_g_cnp_at_Vb0", 0.0)), g["V_per_nu"], "organisers'"


def crop(pe, v0, dv):
    g = pe["gate"]; nu = (g - v0) / dv
    cols = (nu >= NU_LO - 1e-9) & (nu <= NU_HI + 1e-9)
    rows = np.abs(pe["bias"]) <= E_MAX + 1e-9
    out = dict(bias=pe["bias"][rows], gate=g[cols], didv=pe["didv"][np.ix_(rows, cols)],
               panel_meta={"gate_to_filling": {"V_g_cnp": float(v0), "V_per_nu": float(dv)}})
    return out, nu[cols]


def fit(M, pe):
    try:
        pr, _, diag = M.infer_diagnostics(pe, dv_rel_tol=TOL[0], vcnp_tol=TOL[1])
    except NoFitError:
        return None
    return pr.theta, pr.eps, pr.w0w1, diag["r_star"]


def agree(a, b):
    return (a is not None and b is not None and abs(a[0] - b[0]) <= 0.021 and abs(a[1] - b[1]) <= 1.0001
            and abs(a[2] - b[2]) < 1e-6)


def main():
    M = CascadeMatcher()
    w_pe, w_v0, w_dv, _ = calibrated("wong2020", "fig1c_low_res")
    panels = {}
    for key, ds, p in (("wong_A_lowres", "wong2020", "fig1c_low_res"), ("wong_A_highres", "wong2020", "fig1c_high_res"),
                       ("oh_A", "oh2021", "fig1c"), ("wong_B", "wong2020", "fig3a"), ("choi", "choi2021natphys", "fig4a")):
        pe, v0, dv, lab = calibrated(ds, p)
        panels[key] = (pe, v0, dv, lab)
    b, g, D = ohb.load(OH_F)
    panels["oh_B_fig1f"] = (dict(bias=b, gate=g, didv=D), w_v0, w_dv, "Wong A (A, other cooldown)")
    res = {}
    print(f"window: nu {NU_LO}..{NU_HI}, |V_b| <= {E_MAX} mV; C's matcher, tolerances {TOL}")
    for key, (pe, v0, dv, lab) in panels.items():
        c, nu = crop(pe, v0, dv)
        r = fit(M, c) if c["gate"].size >= 3 else None
        res[key] = r
        span = f"nu {nu.min():+.2f}..{nu.max():+.2f} ({nu.size} cols)" if nu.size else "no columns in window"
        print(f"  {key:<15} cal {lab:<27} {span:<28} -> " + ("no fit" if r is None else
              f"theta {r[0]:.2f}  eps {r[1]:g}  w0w1 {r[2]:.1f}  r* {r[3]:.3f}"))
    ref = res["wong_A_lowres"]
    a_ = agree(ref, res["wong_A_highres"]); b_ = agree(ref, res["oh_B_fig1f"])
    c_ = {k: agree(ref, res[k]) for k in ("oh_A", "wong_B", "choi")}
    print(f"(a) same cooldown  low_res vs high_res: {'agree' if a_ else 'differ'}")
    print(f"(b) same device    low_res vs Oh Fig. 1f: {'agree' if b_ else 'differ'}")
    for k, v in c_.items(): print(f"(c) other device   low_res vs {k}: {'agree' if v else 'differ'}")
    nc = sum(c_.values())
    if b_:
        verdict = "SAME-DEVICE AGREES, DISCRIMINATING" if nc <= 1 else "SAME-DEVICE AGREES (not discriminating)"
    elif a_ and nc >= 2:
        verdict = "CONDITIONS DOMINATE"
    else:
        verdict = "MIXED"
    print(f"VERDICT: {verdict} ({nc}/3 different-device pairs agree)")


if __name__ == "__main__":
    main()
