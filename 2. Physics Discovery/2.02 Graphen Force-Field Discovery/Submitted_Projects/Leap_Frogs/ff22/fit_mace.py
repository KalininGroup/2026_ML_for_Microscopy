"""Force/energy matching of VFF parameters to MACE-MP-0. Step A: C-C terms on pristine graphene.
Step B ('MACE-VFF' reference, NOT used for the data fit): Si terms on rattled Si_sub3."""
import json, numpy as np, torch
from ase.io import read
from vff import Topology, energy, DEFAULT
torch.set_default_dtype(torch.float64)
S = read("mace_set.extxyz", ":")

BASE = {n: read(f"models/{n}.extxyz") for n in ["pristine", "Si_sub3", "Si_DV4", "Si_edge2"]}

def topo_for(a):
    """Bond topology from the unrattled reference (same cell), so rattling cannot create false bonds."""
    b = BASE[a.info["model"]].copy(); b.set_cell(a.cell, scale_atoms=True); return Topology(b)

def prepare(confs, smax=0.08):
    confs = [a for a in confs if not (a.info["kind"].startswith("rattle") and float(a.info["kind"][6:]) > smax)]
    return [(topo_for(a), torch.tensor(a.positions), torch.tensor(a.arrays["F_mace"]), a.info["dE"], len(a)) for a in confs]

def fit(data, free, p0, wE=10.0, steps=200):
    logs = {k: torch.tensor(np.log(abs(p0[k])), requires_grad=True) for k in free}
    sign = {k: np.sign(p0[k]) for k in free}
    def params():
        p = dict(p0); p.update({k: sign[k] * torch.exp(v) for k, v in logs.items()}); return p
    opt = torch.optim.LBFGS(list(logs.values()), max_iter=steps, line_search_fn="strong_wolfe", tolerance_grad=1e-10)
    def closure():
        opt.zero_grad(); p = params(); L = 0.0
        for T, x0, Fm, dE, n in data:
            x = x0.clone().requires_grad_(True); E = energy(x, T, p)
            (g,) = torch.autograd.grad(E, x, create_graph=True)
            L = L + ((-g - Fm) ** 2).mean() + wE * ((E - dE) / n) ** 2
        L = L / len(data); L.backward(); return L
    opt.step(closure)
    p = {k: (float(v) if not torch.is_tensor(v) else float(v.detach())) for k, v in params().items()}
    return p, float(closure().detach())

def report(data, p, tag):
    fe, ff, fm = [], [], []
    for T, x0, Fm, dE, n in data:
        x = x0.clone().requires_grad_(True); E = energy(x, T, p); (g,) = torch.autograd.grad(E, x)
        ff.append(((-g - Fm) ** 2).mean().item()); fe.append(((E.item() - dE) / n) * 1000)
        fm.append((Fm ** 2).mean().item())
    print(f"{tag}: force RMSE {np.sqrt(np.mean(ff)):.3f} eV/Å (MACE force RMS {np.sqrt(np.mean(fm)):.2f}), energy RMSE {np.sqrt(np.mean(np.square(fe))):.2f} meV/atom")

pri = prepare([a for a in S if a.info["model"] == "pristine"])
p_cc, L = fit(pri, ["r0_CC", "D_CC", "a_CC", "kth_C", "koop_C"], DEFAULT)
report(pri, p_cc, "C-C fit (pristine)")
print({k: round(v, 4) for k, v in p_cc.items() if k.endswith(("CC", "_C"))}, " k_CC = 2Da^2 = %.2f eV/Å^2" % (2 * p_cc["D_CC"] * p_cc["a_CC"] ** 2))

sub = prepare([a for a in S if a.info["model"] == "Si_sub3"])
p_mace, L = fit(sub, ["r0_SiC", "D_SiC", "a_SiC", "kth_Si", "cos0_Si"], p_cc)
report(sub, p_mace, "Si fit to MACE (Si_sub3)")
print({k: round(v, 4) for k, v in p_mace.items() if "Si" in k}, " k_SiC = %.2f eV/Å^2, th0_Si = %.1f deg" % (2 * p_mace["D_SiC"] * p_mace["a_SiC"] ** 2, np.degrees(np.arccos(p_mace["cos0_Si"]))))
json.dump({"cc": p_cc, "mace_vff": p_mace}, open("params_mace.json", "w"), indent=1)
