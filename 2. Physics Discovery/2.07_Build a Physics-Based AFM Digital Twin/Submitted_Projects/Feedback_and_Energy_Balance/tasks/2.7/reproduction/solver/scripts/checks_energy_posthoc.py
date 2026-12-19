"""POST-HOC rerun of tapping check T3 (energy balance) at several time steps, next to the original failed run (results/before_energy_fix/checks_tapping.json, 256 steps, old kernel).
The rows now come from the kernel after the energy fix (contact-event splitting, RK4-stage work); the same rows from the old kernel are copied from results/before_energy_fix/checks_energy_posthoc.json.
Criteria copied unchanged from PLAN2: |sin(phase)_sim - sin(phase)_theory| <= 0.02 with viscous contact; conservative contact: |E_dis| <= 1e-3 nN nm and sin(phase) within 0.02.
SIMULATED. Writes out/checks_energy_posthoc.json."""
import sys, os, json
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); sys.path.insert(0, ROOT); RES = os.path.join(ROOT, "results")
import numpy as np
from afm_twin import tapping as tp
c = tp.Cantilever(); tip = tp.Tip(); zcs = np.arange(18.0, 5.9, -2.0); rows = []
for n in (256, 512, 1024, 2048):
    visc = tp.sweep_zc(c, tip, tp.Material(1.0, eta=0.02), zcs, dt_per_period=n); cons = tp.sweep_zc(c, tip, tp.Material(1.0), zcs, dt_per_period=n)
    s_err = lambda sw: max(abs(np.sin(r["phase"])-tp.dissipation_phase_prediction(c, r["A"], r["E_dis"])) for r in sw)
    rows.append(dict(steps_per_period=n, viscous_max_sinphi_err=float(s_err(visc)), conservative_max_abs_Edis=float(max(abs(r["E_dis"]) for r in cons)), conservative_max_sinphi_err=float(s_err(cons)),
                     min_Edis_viscous_repulsive=float(min(r["E_dis"] for r in visc if r["A"] < 0.9*c.A0))))
    rows[-1]["pass"] = bool(rows[-1]["viscous_max_sinphi_err"] <= 0.02 and rows[-1]["conservative_max_abs_Edis"] <= 1e-3 and rows[-1]["conservative_max_sinphi_err"] <= 0.02)
OLD = os.path.join(RES, "before_energy_fix"); orig = json.load(open(os.path.join(OLD, "checks_tapping.json")))["T3"]
out = dict(original_round2_256_steps=dict(viscous_max_sinphi_err=orig["max_sinphi_err_viscous"], conservative_max_abs_Edis=orig["max_abs_Edis_conservative"], conservative_max_sinphi_err=orig["max_sinphi_err_conservative"], pass_=orig["pass"]),
           post_hoc_fine_steps_old_kernel=json.load(open(os.path.join(OLD, "checks_energy_posthoc.json")))["post_hoc_fine_steps"], post_hoc_steps_fixed_kernel=rows)
os.makedirs(RES, exist_ok=True); json.dump(out, open(os.path.join(RES, "checks_energy_posthoc.json"), "w"), indent=1); print(json.dumps(out, indent=1))
