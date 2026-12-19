"""Does a data-derived axis change C's real-data fit? Lab log entry 19.

    PYTHONPATH=$HOME/ch-c-inference/src python scripts/real_payoff_c.py

Runs C's `CascadeMatcher.infer` (from a read-only checkout of origin/c/inference, d6e6046) on each
real panel in three arms, all with C's pinned-axis mode (dv_rel_tol=0.01, vcnp_tol=0.5):

    paper-pinned        axes centred on the paper's gate calibration (D's primary mode, D-022)
    A-pinned            axes centred on realaxes.fit_gate_axis (data only)
    A-pinned + deshear  as above, after removing tip gating, only if fit_tip_gating resolves it

The authors' twist angle is printed only as a check after the fit, never used as input.
realaxes is loaded from this tree by file path because both trees name their package ch_team.
"""
import copy, sys
from pathlib import Path

import importlib.util
spec = importlib.util.spec_from_file_location("realaxes", str(Path(__file__).resolve().parents[1] / "src" / "ch_team" / "realaxes.py"))
ra = importlib.util.module_from_spec(spec); spec.loader.exec_module(ra)

import cascade_hunters as ch
from ch_team.inference import CascadeMatcher       # C's, from PYTHONPATH
M = CascadeMatcher()
FLOOR = ra.KAPPA_FLOOR
PANELS = (('wong2020','fig1c_low_res',1.06),('oh2021','fig1c',1.13),('choi2021natphys','fig4a',1.06),('wong2020','fig3a',1.05))
print("theta check is fitted minus the authors' angle, looked at only after the fit")
for ds, p, auth in PANELS:
    e = ch.load_experiment(ds, p)
    pe = {k: e[k] for k in ('bias','gate','didv') }; pe['panel_meta'] = copy.deepcopy(e['panel_meta'])
    a = ra.fit_gate_axis(e); t = ra.fit_tip_gating(e, a)
    def run(pe_, label):
        pr, ax = M.infer(pe_, dv_rel_tol=0.01, vcnp_tol=0.5)
        print(f"  {label:<26} theta {pr.theta:.2f} ({pr.theta-auth:+.2f})  eps {pr.eps:4.1f}  w {pr.w0w1:.1f}  "
              f"| dv {ax.dv_per_nu:6.3f}  v_cnp {ax.v_cnp:+6.2f}  gamma {ax.gamma_tip:+.2f}  de0 {ax.de0:+.2f}  max_p {max(pr.posterior.values()) if pr.posterior else float('nan'):.2f}")
    print(f"== {ds}/{p} (authors {auth}); A: dv {a.dv_per_nu:.3f} v_cnp {a.v_cnp:.2f}; kappa {t.kappa:+.3f}+-{t.sigma:.3f} V/mV")
    run(pe, "paper-pinned (D's mode)")
    pa = copy.deepcopy(pe); g = pa['panel_meta']['gate_to_filling']
    g['V_per_nu'] = a.dv_per_nu; g['V_g_cnp'] = a.v_cnp; g.pop('V_g_cnp_at_Vb0', None)
    run(pa, "A-pinned")
    if abs(t.kappa) > 2 * FLOOR:
        pd = ra.deshear(pa, t.kappa); pd['panel_meta'] = pa['panel_meta']
        run(pd, "A-pinned + deshear")
    else:
        print(f"  {'A-pinned + deshear':<26} not applied: |kappa| below 2 x {FLOOR} V/mV floor")
