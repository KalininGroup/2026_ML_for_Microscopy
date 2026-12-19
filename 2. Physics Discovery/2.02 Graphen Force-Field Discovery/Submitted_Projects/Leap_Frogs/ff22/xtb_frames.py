"""Cheap methods vs DFT on the DFT single-point frames (ft/sp/*.extxyz, CP2K PBE, from dft_singlepoint.py).
Frames: snapshots of the DFT kick trajectories (pristine +z, C next to Si +z/-z, near threshold) and MACE Langevin
frames at 300/1200 K, so bond breaking near Si is covered.

  compute <method> <shard> <nshard>   method: gfn2 | gfn1 (tblite, ETEMP env = electronic temperature in K, default 500)
                                              | mace (MACE-MP-0 medium) | mace_ft (MACE_MODEL = path)
                                      writes ft/cmp/<tag>_<shard>.json  (tag = method, + _T<ETEMP> for xTB if not 500 K)
  analyze                             reads all ft/cmp/*.json, writes ft/cmp/summary.json and prints a table

Metrics per frame group (pristine kick, Si +z kick, Si -z kick, Langevin):
  dE   energy along each trajectory relative to its first frame, method minus DFT (removes the energy zero), RMS in eV
  peak error of the highest relative energy along each kick trajectory (what sets a threshold), mean and max |.| in eV
  F    force RMSE over all components, and over "active" atoms (|F_DFT| > 1 eV/A), eV/A"""
import glob, json, os, sys, time
import numpy as np
from ase.io import read

FT = "ft"; OUT = os.path.join(FT, "cmp")


def frames():
    out = []
    for f in sorted(glob.glob(os.path.join(FT, "sp", "*.extxyz"))):
        a = read(f)
        if a.info.get("converged", False): out.append((os.path.basename(f)[:-7], a))
    return out


def calculator(method):
    if method in ("gfn1", "gfn2"):
        from tblite.ase import TBLite
        return TBLite(method={"gfn1": "GFN1-xTB", "gfn2": "GFN2-xTB"}[method],
                      electronic_temperature=float(os.environ.get("ETEMP", 500)), verbosity=0)
    import torch
    if not hasattr(torch.compiler, "is_compiling"):
        torch.compiler.is_compiling = torch._dynamo.is_compiling
    if method == "mace":
        from mace.calculators import mace_mp
        return mace_mp(model="medium", default_dtype="float64", device="cpu")
    from mace.calculators import MACECalculator
    return MACECalculator(model_paths=os.environ["MACE_MODEL"], default_dtype="float64", device="cpu")


def tag(method):
    T = float(os.environ.get("ETEMP", 500))
    return method + (f"_T{T:g}" if method.startswith("gfn") and T != 500 else "")


def compute(method, shard, nshard):
    os.makedirs(OUT, exist_ok=True); calc = calculator(method); res = []
    todo = frames()[shard::nshard]; t0 = time.time()
    for i, (name, a) in enumerate(todo):
        b = a.copy(); b.calc = calc; t = time.time()
        try:
            e = float(b.get_potential_energy()); f = b.get_forces().round(5).tolist(); ok = True
        except Exception as ex:  # SCF failure: keep the frame, mark it
            e, f, ok = None, None, False; print(name, "FAILED", ex, flush=True)
        res.append(dict(name=name, E=e, F=f, ok=ok, s=round(time.time() - t, 1)))
        print(f"{i + 1}/{len(todo)} {name} E={e} {time.time() - t:.0f} s", flush=True)
    json.dump(dict(method=tag(method), frames=res), open(os.path.join(OUT, f"{tag(method)}_{shard}.json"), "w"))
    print(f"done {len(todo)} frames in {time.time() - t0:.0f} s")


def group(src):
    if src.startswith("mace_langevin"): return "Langevin 300/1200 K"
    return {"dft_pristine_p": "pristine kick +z", "dft_si_nb_p": "Si-site kick +z", "dft_si_nb_m": "Si-site kick -z"}[
        src.split("_ot_")[0]]


def analyze():
    ref = {n: a for n, a in frames()}
    meth = {}
    for f in glob.glob(os.path.join(OUT, "*_*.json")):
        if f.endswith("summary.json"): continue
        d = json.load(open(f)); meth.setdefault(d["method"], []).extend(d["frames"])
    summ = []
    for m, rows in sorted(meth.items()):
        by = {r["name"]: r for r in rows if r["ok"] and r["name"] in ref}
        nfail = sum(not r["ok"] for r in rows)
        traj = {}
        for n in by:
            a = ref[n]; traj.setdefault(a.info["src"], []).append((a.info["t_fs"], n))
        stats = {}
        for src, lst in traj.items():
            lst.sort(); g = group(src); s = stats.setdefault(g, dict(dE=[], peak=[], F=[], Fa=[]))
            e_ref = np.array([ref[n].info["dft_energy"] for _, n in lst]); e_m = np.array([by[n]["E"] for _, n in lst])
            d_ref, d_m = e_ref - e_ref[0], e_m - e_m[0]
            s["dE"].extend((d_m - d_ref)[1:])
            if not src.startswith("mace_langevin"): s["peak"].append(d_m.max() - d_ref.max())
            for _, n in lst:
                fr = ref[n].arrays["dft_forces"]; fm = np.array(by[n]["F"])
                s["F"].extend((fm - fr).ravel()); act = np.linalg.norm(fr, axis=1) > 1.0
                s["Fa"].extend((fm[act] - fr[act]).ravel())
        for g, s in sorted(stats.items()):
            rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) if len(x) else None
            summ.append(dict(method=m, group=g, n_frames=sum(1 for n in by if group(ref[n].info["src"]) == g),
                             n_failed=nfail, dE_rms=rms(s["dE"]),
                             peak_mean=float(np.mean(s["peak"])) if s["peak"] else None,
                             peak_maxabs=float(np.max(np.abs(s["peak"]))) if s["peak"] else None,
                             F_rmse=rms(s["F"]), F_rmse_active=rms(s["Fa"]),
                             s_per_frame=float(np.mean([r["s"] for r in rows]))))
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(f"{'method':12s} {'group':22s} {'n':>4s} {'dE rms':>7s} {'peak':>7s} {'|peak|max':>9s} {'F rmse':>7s} {'F act':>7s} {'s/fr':>5s}")
    for r in summ:
        f = lambda x, p=3: "-" if x is None else f"{x:.{p}f}"
        print(f"{r['method']:12s} {r['group']:22s} {r['n_frames']:4d} {f(r['dE_rms']):>7s} {f(r['peak_mean']):>7s} "
              f"{f(r['peak_maxabs']):>9s} {f(r['F_rmse']):>7s} {f(r['F_rmse_active']):>7s} {r['s_per_frame']:5.0f}")


if __name__ == "__main__":
    if sys.argv[1] == "compute": compute(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else: analyze()
