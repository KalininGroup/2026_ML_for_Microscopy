"""Code smoke test on synthetic maps only (seed 7, not part of the registered controls): engine parity with no
directions, timing, and a sanity print. Usage: python smoke.py SRC SUPPORT DEVICE"""
import sys, time, os
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from chreal.panels import PANELS, load_panel
from chreal.library import Library, add_qmc, add_run
from chreal.engine import fit_maps
from chreal.realfit import CONFIG, select, make_search, blocks, estimate
from portfit import fit_proj, Directions
sup, dev = sys.argv[2], int(sys.argv[3])
p = load_panel(*PANELS[0]); bias, gate, _, nu = select(p); S = make_search(p, bias, gate)
lib = Library(); labels = lib.labels()
ref = Library(names=[])
ki = add_run(ref, f"{sup}/temperatures/th105_e06_r8_T116/spectrum.npz", "lmf", 1.05, 6.0, 0.8)
kh = add_run(ref, f"{sup}/orbitals/th105_e06_r8_HF_T116/spectrum.npz", "hf", 1.05, 6.0, 0.8)
k2 = add_run(ref, f"{sup}/orbitals/th105_e06_r8_HF2_T116/spectrum.npz", "hf2", 1.05, 6.0, 0.8)
kq = add_qmc(ref)
print("ref nu grids", [len(it["nu"]) for it in ref.items], "lib nu sets", sorted({len(it["nu"]) for it in lib.items}))
rng = np.random.default_rng(7)
maps = []
for k in (ki, kq, 5):
    q = nuisance_off(); q.update(V_cnp=p["V_cnp"] + 0.3, dV_per_nu=p["dV"] * 1.01, dE0=0.5, gamma_tip=0.1, T_exp=p["T_K"], V_mod=p["V_mod"],
                                 sigma_E=1.0, r_cf=1.0 if k != 5 else 0.1, noise_white=0.035, noise_floor=0.012)
    L = ref if k != 5 else lib
    with np.errstate(over="ignore"):
        maps.append(make_pseudo(L.cascade(k), q, Grid(bias, gate), rng, max_nu_gap=0.151, clip_gate=False)["didv"])
X = np.stack(maps); lab = blocks(nu, CONFIG["block_nu"])
t0 = time.perf_counter(); r0 = fit_maps(lib, S, X, devices=(dev,), topk=8); t1 = time.perf_counter()
r1 = fit_proj(lib, S, X, None, device=dev, topk=8); t2 = time.perf_counter()
print("parity plain vs engine: max|tk_tot diff|", float(np.abs(r0["tk_tot"] - r1["tk_tot"]).max()), "cfg equal", bool((r0["tk_cfg"] == r1["tk_cfg"]).all()),
      "engine s", round(t1 - t0, 2), "proj-path s", round(t2 - t1, 2))
D = Directions(ref, ki, [(kq, "total"), (kh, "fc"), (k2, "fc")], S.T_K, S.V_mod)
t0 = time.perf_counter(); r2 = fit_proj(lib, S, X, D, device=dev, topk=8); t3 = time.perf_counter()
print("projected fit s", round(t3 - t0, 2), "for", len(X), "maps, n_col", len(gate))
d = D(lib.items[0]["nu"], 1.0, 0.15)
print("direction norms (rows mean)", [float(np.sqrt((x ** 2).sum(1)).mean()) for x in d], "template norm", float(np.sqrt((lib.rows(0, S.T_K, S.V_mod, 1.0, 0.15) ** 2).sum(1)).mean()))
for b, nm in enumerate(("lmf_total", "qmc_total", "lib5")):
    print(nm, "plain", np.round(estimate(r1["tk_col"][:, b], labels, lab, 200, 1)["mean"], 4), "proj", np.round(estimate(r2["tk_col"][:, b], labels, lab, 200, 1)["mean"], 4),
          "misfit", round(float(r1["tk_tot"][:, b, 0].min()), 4), round(float(r2["tk_tot"][:, b, 0].min()), 4))
# single-map reference path equals batched path
r3 = fit_proj(lib, S, X[1], D, device=dev, topk=8)
print("single vs batched max diff", float(np.abs(r3["tk_tot"][:, 0] - r2["tk_tot"][:, 1]).max()))
