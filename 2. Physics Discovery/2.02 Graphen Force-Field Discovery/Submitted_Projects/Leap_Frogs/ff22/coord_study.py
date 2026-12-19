"""Coordination-dependent Si: relax 2-, 3- and 4-fold Si (Si_edge2, Si_sub3, Si_DV4) from a flat and a buckled start
with MACE-MP-0, GFN2-xTB or the VFF, and tabulate Si-C (3D, projected), C-Si-C angles, Si height and energies.
  python coord_study.py relax mace|gfn2        -> coord_<calc>.json, models/coord/<model>_<start>_<calc>.extxyz
Starts: 'flat' = Si put at the mean height of its C neighbours; 'up' = Si lifted by +0.7 Å."""
import sys, os, json, numpy as np, warnings
warnings.filterwarnings("ignore")
from ase.io import read, write
from ase.optimize import BFGS, FIRE
from ase.constraints import FixedLine

MODELS = ["Si_edge2", "Si_sub3", "Si_DV4"]


def si_geom(s, rc=2.2):
    sym = np.array(s.get_chemical_symbols()); k = int(np.where(sym == "Si")[0][0])
    d = s.get_distances(k, range(len(s)), mic=True, vector=True); r = np.linalg.norm(d, axis=1)
    nn = np.where((r > 0) & (r < rc))[0]; v = d[nn]
    ang = [float(np.degrees(np.arccos(np.clip(v[a] @ v[b] / r[nn[a]] / r[nn[b]], -1, 1))))
           for a in range(len(nn)) for b in range(a + 1, len(nn))]
    # second shell: C within 3.2 Å in-plane, excluding first shell -> local sheet height (works for CN2 too)
    ring = np.where((np.linalg.norm(d[:, :2], axis=1) < 3.2) & (r > 0))[0]
    return dict(CN=len(nn), r3d=np.round(r[nn], 3).tolist(), rproj=np.round(np.linalg.norm(v[:, :2], axis=1), 3).tolist(),
                angles=np.round(sorted(ang), 1).tolist(), h_nb=round(float(-v[:, 2].mean()), 3),
                h_local=round(float(-d[ring, 2].mean()), 3))


def start(s, kind):
    s = s.copy(); sym = np.array(s.get_chemical_symbols()); k = int(np.where(sym == "Si")[0][0])
    z0 = np.median(s.positions[:, 2]); s.positions[:, 2] = z0 + 0.0 * (s.positions[:, 2] - z0)  # flatten the sheet
    if kind == "up": s.positions[k, 2] += 0.7
    s.rattle(0.01, seed=3); return s


def calculator(name):
    if name in ("mace", "mace32"):
        from mace.calculators import mace_mp
        return mace_mp(model="medium", default_dtype="float64" if name == "mace" else "float32", device="cpu")
    if name in ("gfn2", "gfn1"):
        from tblite.ase import TBLite
        return TBLite(method={"gfn2": "GFN2-xTB", "gfn1": "GFN1-xTB"}[name], electronic_temperature=500.0, verbosity=0)
    raise SystemExit(name)


def relax(calc_name, models=MODELS, starts=("flat", "up"), fmax=0.02):
    calc = calculator(calc_name); os.makedirs("models/coord", exist_ok=True)
    out = json.load(open(f"coord_{calc_name}.json")) if os.path.exists(f"coord_{calc_name}.json") else {}
    for m in models:
        for st in starts:
            key = f"{m}_{st}"
            if key in out: continue
            s = start(read(f"models/{m}.extxyz"), st); s.calc = calc
            opt = BFGS(s, logfile=None, maxstep=0.1); opt.run(fmax=fmax, steps=600)
            g = si_geom(s); g.update(E=float(s.get_potential_energy()), steps=opt.nsteps,
                                     fmax=float(np.abs(s.get_forces()).max()), N=len(s))
            write(f"models/coord/{key}_{calc_name}.extxyz", s); out[key] = g
            json.dump(out, open(f"coord_{calc_name}.json", "w"), indent=1)
            print(calc_name, key, {k: g[k] for k in ("CN", "r3d", "angles", "h_nb", "h_local", "E", "steps")}, flush=True)
    return out


HS = [0.0, 0.1, 0.2, 0.4, 0.8, 1.2]


def scan_start(m, h):
    """Flattened MACE model, Si at height h; returns atoms and the indices whose z is held (Si + atoms > 7 Å in plane)."""
    s = read(f"models/{m}.extxyz"); z0 = np.median(s.positions[:, 2]); s.positions[:, 2] = z0
    k = s.get_chemical_symbols().index("Si"); s.positions[k, 2] += h
    L = s.cell.diagonal()[:2]; d = (s.positions[:, :2] - s.positions[k, :2] + L / 2) % L - L / 2
    fix = [k] + list(np.where(np.hypot(*d.T) > 7.0)[0]); return s, fix


def scan_mace():
    from ase.constraints import FixCartesian
    calc = calculator("mace32"); out = json.load(open("coord_scan_mace.json")) if os.path.exists("coord_scan_mace.json") else {}
    for m in ["Si_DV4", "Si_edge2", "Si_sub3"]:
        for h in HS:
            key = f"{m}_{h}"
            if key in out: continue
            s, fix = scan_start(m, h); s.set_constraint(FixCartesian(fix, mask=(0, 0, 1))); s.calc = calc
            s.rattle(0.005, seed=2); BFGS(s, logfile=None, maxstep=0.15).run(fmax=0.03, steps=800)
            g = si_geom(s); g["E"] = float(s.get_potential_energy()); out[key] = g
            json.dump(out, open("coord_scan_mace.json", "w"), indent=1)
            print("scan", key, "E %.3f r3d %s" % (g["E"], g["r3d"]), flush=True)


def scan_vff(p, models=MODELS):
    from vff import Topology, relax as vrelax
    out = {}
    for m in models:
        T = Topology(read(f"models/{m}.extxyz"))
        for h in HS:
            s, fix = scan_start(m, h); a = vrelax(s, p, T, fixz=fix, gtol=1e-5); out[f"{m}_{h}"] = float(a.info["E_vff"])
    return out


def vff_fit():
    """Negative result, kept for the record: an angle-only coordination term does not stop the buckling. Fit the 4-fold and 2-fold Si angle terms to MACE forces/energies on rattled Si_DV4 / Si_edge2 (mace_set.extxyz);
    C-C and Si-C bond terms and the 3-fold Si term stay at the MACE-VFF values. Then relax old and new VFF from both starts."""
    import torch
    from vff import Topology, energy, relax as vrelax
    torch.set_default_dtype(torch.float64)
    p_old = json.load(open("params_mace.json"))["mace_vff"]
    p0 = dict(p_old, kth_Si4=2.0, cos0_Si4=0.0, kth_Si2=2.0, cos0_Si2=-0.1)
    base = {m: read(f"models/{m}.extxyz") for m in MODELS}
    S = [a for a in read("mace_set.extxyz", ":") if a.info["model"] in ("Si_DV4", "Si_edge2") and a.info["kind"].startswith("rattle")
         and float(a.info["kind"][6:]) <= 0.08]
    data = []
    for a in S:
        b = base[a.info["model"]].copy(); b.set_cell(a.cell, scale_atoms=True)
        data.append((Topology(b), torch.tensor(a.positions), torch.tensor(a.arrays["F_mace"]), a.info["dE"], len(a)))
    free = ["kth_Si4", "cos0_Si4", "kth_Si2", "cos0_Si2"]
    raw = {k: torch.tensor(float(p0[k]), requires_grad=True) for k in free}
    def params():
        p = dict(p0); p.update({k: (torch.nn.functional.softplus(v) if k.startswith("kth") else torch.tanh(v)) for k, v in raw.items()}); return p
    for k in free:  # invert the transforms for the start values
        with torch.no_grad(): raw[k].copy_(torch.log(torch.expm1(torch.tensor(p0[k]))) if k.startswith("kth") else torch.atanh(torch.tensor(p0[k])))
    opt = torch.optim.LBFGS(list(raw.values()), max_iter=300, line_search_fn="strong_wolfe")
    def loss():
        opt.zero_grad(); p = params(); L = 0.0
        for T, x0, Fm, dE, n in data:
            x = x0.clone().requires_grad_(True); E = energy(x, T, p); (g,) = torch.autograd.grad(E, x, create_graph=True)
            L = L + ((-g - Fm) ** 2).mean()
        L = L / len(data); L.backward(); return L
    def frmse(p):
        out = []
        for T, x0, Fm, dE, n in data:
            x = x0.clone().requires_grad_(True); (g,) = torch.autograd.grad(energy(x, T, p), x); out.append(((-g - Fm) ** 2).mean().item())
        return float(np.sqrt(np.mean(out)))
    print("force RMSE on DV4+edge2 rattles, old VFF: %.3f eV/Å" % frmse(p_old))
    opt.step(loss); p_new = {k: float(v.detach()) if torch.is_tensor(v) else v for k, v in params().items()}
    print("new VFF: %.3f eV/Å;" % frmse(p_new), {k: round(p_new[k], 3) for k in free},
          "theta0: Si4 %.1f°, Si2 %.1f°" % (np.degrees(np.arccos(p_new["cos0_Si4"])), np.degrees(np.arccos(p_new["cos0_Si2"]))))
    res = {"params_new": p_new}
    for tag, p in (("old", p_old), ("new", p_new)):
        for m in MODELS:
            for st in ("flat", "up"):
                a0 = start(base[m], st); a = vrelax(a0, p, Topology(base[m]))
                g = si_geom(a); g["E"] = float(a.info["E_vff"]); res[f"{tag}_{m}_{st}"] = g
                print(f"VFF {tag} {m:9s} {st:4s} r3d {g['r3d']} angles {g['angles']} h_nb {g['h_nb']:+.2f} h_loc {g['h_local']:+.2f} E {g['E']:.3f}")
    json.dump(res, open("coord_vff_angle.json", "w"), indent=1)


def fit_oop():
    """Fit the Si planarity stiffness koop_Si4 / koop_Si2 so the VFF energy-vs-height curves match MACE (coord_scan_mace.json).
    Angle terms for 4-/2-fold Si are set to their MACE-relaxed angles with the 3-fold stiffness (kth_Si4 = kth_Si2 = kth_Si)."""
    from scipy.optimize import minimize
    ref = json.load(open("coord_scan_mace.json")); p_old = json.load(open("params_mace.json"))["mace_vff"]
    E_ = lambda v: v["E"] if isinstance(v, dict) else v
    rel = lambda e, m: np.array([E_(e[f"{m}_{h}"]) - E_(e[f"{m}_0.0"]) for h in HS])
    base = dict(p_old, kth_Si4=p_old["kth_Si"], cos0_Si4=0.0, kth_Si2=p_old["kth_Si"], cos0_Si2=float(np.cos(np.radians(90.7))))
    def loss(lk):
        p = dict(base, koop_Si4=float(np.exp(lk[0])), koop_Si2=float(np.exp(lk[1]))); e = scan_vff(p, ["Si_DV4", "Si_edge2"])
        return sum(np.sum((rel(e, m) - rel(ref, m)) ** 2) for m in ("Si_DV4", "Si_edge2"))
    r = minimize(loss, [np.log(2.0), np.log(2.0)], method="Nelder-Mead", options=dict(xatol=0.02, fatol=1e-5, maxiter=80))
    p_new = dict(base, koop_Si4=float(np.exp(r.x[0])), koop_Si2=float(np.exp(r.x[1])))
    e_old, e_new = scan_vff(p_old), scan_vff(p_new)
    print("koop_Si4 %.2f, koop_Si2 %.2f eV/Å^2" % (p_new["koop_Si4"], p_new["koop_Si2"]))
    print("E(h) - E(0) in eV, h =", HS)
    for m in MODELS:
        print(f"  {m:9s} MACE {rel(ref, m).round(3)}\n            old  {rel(e_old, m).round(3)}\n            new  {rel(e_new, m).round(3)}")
    res = dict(params_new=p_new, HS=HS, mace={m: rel(ref, m).tolist() for m in MODELS}, old={m: rel(e_old, m).tolist() for m in MODELS},
               new={m: rel(e_new, m).tolist() for m in MODELS})
    # free relaxations with the new law, both starts
    from vff import Topology, relax as vrelax
    for m in MODELS:
        for st in ("flat", "up"):
            a = vrelax(start(read(f"models/{m}.extxyz"), st), p_new, Topology(read(f"models/{m}.extxyz"))); g = si_geom(a)
            res[f"relax_{m}_{st}"] = g; print(f"  new VFF {m:9s} {st:4s} r3d {g['r3d']} proj {g['rproj']} h_nb {g['h_nb']:+.2f}")
    json.dump(res, open("coord_vff.json", "w"), indent=1)
    p_all = json.load(open("params_mace.json")); p_all["coord_vff"] = p_new; json.dump(p_all, open("params_mace.json", "w"), indent=1)


def fit_smooth():
    """Fit the smooth Si term (vff.si_smooth: k(N), w(N) at N = 2, 3, 4) to the MACE height scans of all three models at once,
    on top of the coord_vff bond and angle terms (z-based koop_Si4/2 switched off). Then free relaxations from both starts."""
    from scipy.optimize import minimize
    ref = json.load(open("coord_scan_mace.json")); p0 = dict(json.load(open("params_mace.json"))["coord_vff"], koop_Si4=0.0, koop_Si2=0.0)
    E_ = lambda v: v["E"] if isinstance(v, dict) else v
    rel = lambda e, m: np.array([E_(e[f"{m}_{h}"]) - E_(e[f"{m}_0.0"]) for h in HS])
    names = ["ksm_2", "ksm_3", "ksm_4", "wsm_2", "wsm_3", "wsm_4"]
    mk = lambda lx: dict(p0, **{n: float(np.exp(v)) for n, v in zip(names, lx)})
    def loss(lx):
        e = scan_vff(mk(lx)); return sum(np.sum((rel(e, m) - rel(ref, m)) ** 2) for m in MODELS)
    x0 = np.log([6.3, 13.4, 2.3, 0.43, 0.30, 1.0])
    r = minimize(loss, x0, method="Nelder-Mead", options=dict(xatol=0.02, fatol=1e-5, maxiter=int(os.environ.get("MAXIT", 300))))
    p_new = mk(r.x); e_new = scan_vff(p_new); e_old = scan_vff(json.load(open("params_mace.json"))["coord_vff"])
    print("fit:", {n: round(p_new[n], 3) for n in names}, "loss %.4f" % r.fun)
    print("E(h) - E(0) in eV, h =", HS)
    for m in MODELS:
        print(f"  {m:9s} MACE   {rel(ref, m).round(3)}\n            coord  {rel(e_old, m).round(3)}\n            smooth {rel(e_new, m).round(3)}")
    res = dict(params=p_new, loss=float(r.fun), HS=HS, mace={m: rel(ref, m).tolist() for m in MODELS},
               coord_vff={m: rel(e_old, m).tolist() for m in MODELS}, smooth={m: rel(e_new, m).tolist() for m in MODELS})
    from vff import Topology, relax as vrelax
    for m in MODELS:
        for st in ("flat", "up"):
            a = vrelax(start(read(f"models/{m}.extxyz"), st), p_new, Topology(read(f"models/{m}.extxyz"))); g = si_geom(a)
            res[f"relax_{m}_{st}"] = g; print(f"  smooth VFF {m:9s} {st:4s} r3d {g['r3d']} proj {g['rproj']} h_nb {g['h_nb']:+.2f}")
    json.dump(res, open("coord_smooth.json", "w"), indent=1)
    p_all = json.load(open("params_mace.json")); p_all["smooth_vff"] = p_new; json.dump(p_all, open("params_mace.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "relax":
        relax(sys.argv[2], models=sys.argv[3].split(",") if len(sys.argv) > 3 else MODELS,
              starts=tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("flat", "up"))
    elif sys.argv[1] == "vff":
        vff_fit()
    elif sys.argv[1] == "fit_oop":
        fit_oop()
    elif sys.argv[1] == "fit_smooth":
        fit_smooth()
    elif sys.argv[1] == "scan":
        scan_mace()
