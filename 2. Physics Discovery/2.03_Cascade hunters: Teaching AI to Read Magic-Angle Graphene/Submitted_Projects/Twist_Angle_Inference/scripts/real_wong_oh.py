"""Do Wong 2020 and Oh 2021 ("Device A" in both papers) agree? Lab log entry 24.

    PYTHONPATH=$HOME/ch-b-features/src python scripts/real_wong_oh.py

The organisers ask this explicitly for Task 3. Two checks:

1. theta^2 consistency. On one gate the lever arm scales as theta^2. With the reported angles (Wong
   1.06 deg, Oh 1.13 deg) the ratio should be (1.13/1.06)^2 = 1.136; the measured ratio, and the
   angle at Oh's location it implies under the same-gate hypothesis, test that hypothesis.

2. Cascade features. B's feature extractor (origin/b/features at c21028b, run read-only from a
   detached checkout and credited to B: `prepare_real` then `find_resets` / `find_pinned_windows`,
   B's defaults, unmodified) on each scan under three filling axes: the paper's calibration, A's
   data-derived axis (realaxes.fit_gate_axis), and A's axis after deshearing (Wong only; Oh's tilt is
   unresolved). prepare_real crops both to |V_b| <= 40 mV, which equalises the bias windows.
   Reading rule fixed before the run: a Wong reset "agrees" if an Oh reset lies within 0.2 nu.

realaxes is loaded from this tree by file path because both trees name their package ch_team.
"""
import importlib.util
from pathlib import Path
import numpy as np
import cascade_hunters as ch
from cascade_hunters.io import gate_to_nu
from ch_team.features import prepare_real, find_resets, find_pinned_windows      # B's, read-only

_spec = importlib.util.spec_from_file_location(
    "realaxes", Path(__file__).resolve().parents[1] / "src" / "ch_team" / "realaxes.py")
ra = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ra)
TOL = 0.2


def feats(didv, bias, nu):
    d, b, n = prepare_real(didv, bias, nu)
    return [r["nu"] for r in find_resets(d, b, n)], [(w["start_nu"], w["end_nu"]) for w in find_pinned_windows(d, b, n)]


def main():
    scans = {}
    for key, ds, p in (("Wong", "wong2020", "fig1c_low_res"), ("Oh", "oh2021", "fig1c")):
        e = ch.load_experiment(ds, p)
        g = np.asarray(e["gate"], float); didv = np.asarray(e["didv"], float); bias = np.asarray(e["bias"], float)
        a = ra.fit_gate_axis(e); t = ra.fit_tip_gating(e, a)
        axes = {"paper": gate_to_nu(g, e["panel_meta"]), "A data": (g - a.v_cnp) / a.dv_per_nu}
        maps = {"paper": didv, "A data": didv}
        if t.verdict == "supported":
            pe = ra.deshear(dict(bias=bias, gate=g, didv=didv), t.kappa)
            axes["A data + deshear"] = (np.asarray(pe["gate"]) - a.v_cnp) / a.dv_per_nu
            maps["A data + deshear"] = np.asarray(pe["didv"], float)
        scans[key] = dict(e=e, a=a, t=t, axes=axes, maps=maps, bias=bias,
                          theta=e["panel_meta"]["twist_angle_deg"], T=e["panel_meta"].get("temperature_K"))

    w, o = scans["Wong"], scans["Oh"]
    print("1. theta^2 consistency (same gate => dv ratio = (theta_Oh/theta_Wong)^2)")
    for name, dw, do, sw, so in (("A data", w["a"].dv_per_nu, o["a"].dv_per_nu, w["a"].sigma["dv_per_nu"], o["a"].sigma["dv_per_nu"]),
                                 ("paper", w["e"]["panel_meta"]["gate_to_filling"]["V_per_nu"],
                                  o["e"]["panel_meta"]["gate_to_filling"]["V_per_nu"], 0.0, 0.0)):
        r = do / dw; sr = r * np.hypot(sw / dw, so / do); pred = (o["theta"] / w["theta"]) ** 2
        imp = w["theta"] * np.sqrt(r)
        z = f", {abs(r - pred) / sr:.1f} sigma from the prediction" if sr else ""
        print(f"   {name:<7} Wong {dw:.3f}, Oh {do:.3f} V/nu; ratio {r:.3f}" + (f" ± {sr:.3f}" if sr else "")
              + f" vs predicted {pred:.3f}{z}; implied angle at Oh's location {imp:.3f} deg"
              + (f" ± {0.5 * imp * sr / r:.3f}" if sr else "") + f" (reported {o['theta']})")
    print(f"   conditions: Wong ~{w['T']} K, Oh {o['T']} K; tip gating Wong {w['t'].kappa:+.3f} ({w['t'].verdict}), "
          f"Oh {o['t'].kappa:+.3f} ({o['t'].verdict})")

    print(f"\n2. cascade features with B's extractor (resets in nu; agree = within {TOL} nu)")
    for axis in ("paper", "A data", "A data + deshear"):
        rw = wo = None
        out = {}
        for key, s in scans.items():
            ax = axis if axis in s["axes"] else "A data"
            out[key] = feats(s["maps"][ax], s["bias"], s["axes"][ax]) + (ax,)
        rw, ww, axw = out["Wong"]; ro, wo, axo = out["Oh"]
        match = [(x, min(ro, key=lambda y: abs(y - x))) for x in rw] if ro else []
        agree = [(x, y) for x, y in match if abs(x - y) <= TOL]
        print(f"   axis {axis:<17} Wong ({axw}) resets {np.round(rw, 2).tolist()}")
        print(f"   {'':<22} Oh   ({axo}) resets {np.round(ro, 2).tolist()}")
        print(f"   {'':<22} agree {len(agree)}/{len(rw)}"
              + (f", mean |dnu| of agreeing pairs {np.mean([abs(x - y) for x, y in agree]):.2f}" if agree else "")
              + f"; pinned windows Wong {len(ww)}, Oh {len(wo)}")


if __name__ == "__main__":
    main()
