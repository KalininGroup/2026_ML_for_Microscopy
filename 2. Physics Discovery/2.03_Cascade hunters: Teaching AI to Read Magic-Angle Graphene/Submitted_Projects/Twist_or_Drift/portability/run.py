"""Portability study: can projecting out known solver differences give a transportable twist-angle estimate?

Subcommands (all paths are arguments; nothing is written outside --out and --scratch):

  real      projected / placebo / plain fits of the four measured scans (label-free outputs only)
  controls  known-target simulations in one scan geometry (off-grid IPT; solver swaps at the reference material)
  check     second computation: explicit least-squares partial misfit on CPU float64, sealed-table parity
  analyze   frozen gates and tables; reads the measured angles ONLY here, from --labels

See PROTOCOL.md (frozen before the first real fit) for the hypotheses, gates, seeds and thresholds.
"""
import argparse, glob, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=("real", "controls", "check", "analyze"))
ap.add_argument("--src", required=True, help="directory holding the chreal package (project src)")
ap.add_argument("--support", default=None, help="directory with offgrid/, boundary/, orbitals/, temperatures/")
ap.add_argument("--out", required=True); ap.add_argument("--scratch", default=None)
ap.add_argument("--device", type=int, default=1); ap.add_argument("--panel", type=int, default=0)
ap.add_argument("--sealed", default=None, help="sealed real_predictions.csv (read only; parity check)")
ap.add_argument("--labels", default=None, help="JSON {dataset: measured angle}; read by `analyze` only")
ap.add_argument("--reps", type=int, default=2); ap.add_argument("--cpu-panels", default="0")
a = ap.parse_args()
sys.path.insert(0, a.src); sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

SEED_SIM, SEED_BOOT_SIM, CENTRE = 912701, 912702, 1.05
SETS = {"plain": None, "proj_all": (("qmc", "hf", "hf2"), False), "plac_all": (("qmc", "hf", "hf2"), True),
        "proj_hf": (("hf", "hf2"), False), "plac_hf": (("hf", "hf2"), True),
        "proj_q": (("qmc",), False), "plac_q": (("qmc",), True)}
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)


def jd(o):
    return json.dumps(o, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))


def refs():
    from chreal.library import Library, add_qmc, add_run
    ref = Library(names=[])
    s = a.support
    idx = dict(ipt=add_run(ref, f"{s}/temperatures/th105_e06_r8_T116/spectrum.npz", "lmf_ref_11.6K", 1.05, 6.0, 0.8),
               hf=add_run(ref, f"{s}/orbitals/th105_e06_r8_HF_T116/spectrum.npz", "hf_ref_11.6K", 1.05, 6.0, 0.8),
               hf2=add_run(ref, f"{s}/orbitals/th105_e06_r8_HF2_T116/spectrum.npz", "hf2_ref_11.6K", 1.05, 6.0, 0.8),
               qmc=add_qmc(ref))
    return ref, idx


def make_dirs(ref, idx, S, name):
    from portfit import Directions
    if SETS[name] is None:
        return None
    mem, mir = SETS[name]
    return Directions(ref, idx["ipt"], [(idx[m], "total" if m == "qmc" else "fc") for m in mem], S.T_K, S.V_mod, mirror=mir)


if a.cmd == "real":
    from chreal.panels import PANELS, PAIRS, load_panel
    from chreal.library import Library
    from chreal.engine import decode
    from chreal.realfit import CONFIG, select, make_search, blocks, bootstrap, summarise
    from portfit import fit_proj, joint_bootstrap
    lib = Library(); labels = lib.labels(); ref, idx = refs()
    scr = Path(a.scratch); scr.mkdir(parents=True, exist_ok=True)
    res, keep = {}, {}
    for ds, pn in PANELS:
        p = load_panel(ds, pn)
        bias, gate, X, nu = select(p)
        S = make_search(p, bias, gate)
        lab = blocks(nu, CONFIG["block_nu"])
        res[p["key"]] = dict(n_col=len(gate), n_bias=len(bias))
        for name in ("plain", "proj_all", "plac_all"):
            t0 = time.perf_counter()
            r = fit_proj(lib, S, X, make_dirs(ref, idx, S, name), device=a.device, topk=CONFIG["topk"])
            tk, total = r["tk_col"][:, 0], r["tk_tot"][:, 0, 0]
            freq, _ = bootstrap(tk, lab, CONFIG["n_boot"], CONFIG["seed"])
            s = summarise(labels, freq, total)
            k = s["best_index"]
            s.update(nuisance=decode(S, r["tk_cfg"][k, 0, 0]), total=total, freq=freq, seconds=time.perf_counter() - t0,
                     theta_marginal={f"{t:.2f}": float(freq[np.isclose(labels[:, 0], t)].sum()) for t in np.unique(labels[:, 0])})
            res[p["key"]][name] = s
            keep[(p["key"], name)] = (tk, lab)
            np.savez_compressed(scr / f"real_{ds}_{pn}_{name}.npz", tk_col=tk, tk_cfg=r["tk_cfg"][:, 0], total=total, lab=lab)
            print(p["key"], name, "done", round(s["seconds"], 1), "s", flush=True)
    dev = {}
    for ds, (pa, pb) in PAIRS.items():
        dev[ds] = {}
        for name in ("plain", "proj_all", "plac_all"):
            (ta, la), (tb, lb) = keep[(f"{ds}/{pa}", name)], keep[(f"{ds}/{pb}", name)]
            dev[ds][name] = dict(joint=joint_bootstrap([ta, tb], [la, lb], labels, CONFIG["n_boot"], CONFIG["seed"]),
                                 average=np.mean([res[f"{ds}/{pa}"][name]["mean"], res[f"{ds}/{pb}"][name]["mean"]], 0))
    parity = None
    if a.sealed:
        rows = [l.split(",") for l in Path(a.sealed).read_text().strip().splitlines()[1:]]
        parity = {f"{r[0]}/{r[1]}": dict(sealed=[float(r[2]), float(r[3]), float(r[4])],
                                         plain=res[f"{r[0]}/{r[1]}"]["plain"]["mean"]) for r in rows}
        for v in parity.values():
            v["max_abs_diff_after_rounding"] = float(np.max(np.abs(np.round(v["plain"], 4) - np.array(v["sealed"]))))
        parity["sealed_sha256"] = hashlib.sha256(Path(a.sealed).read_bytes()).hexdigest()
    (out / "real_label_free.json").write_text(jd(dict(panels=res, devices=dev, parity=parity, config=CONFIG,
                                                      utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))))

elif a.cmd == "controls":
    from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
    from chreal.panels import PANELS, load_panel
    from chreal.library import Library, add_run
    from chreal.realfit import CONFIG, select, make_search, blocks, estimate
    from portfit import fit_proj
    ds, pn = PANELS[a.panel]
    p = load_panel(ds, pn)                                   # geometry and calibration only; didv is not used here
    bias, gate, _, nu_nom = select(p)
    S = make_search(p, bias, gate)
    lib = Library(); labels = lib.labels(); ref, idx = refs()
    tru = Library(names=[])
    truths = []
    for f in sorted(glob.glob(f"{a.support}/offgrid/ipt_*.npz") + glob.glob(f"{a.support}/boundary/ipt_*.npz")):
        t, e, w = (int(x) for x in Path(f).stem.split("_")[1:4])
        th, ep, ww = t / 100.0, e / 10.0, w / 100.0
        k = add_run(tru, f, Path(f).stem, th, ep, ww)
        truths.append(("offgrid" if 1.0 - 1e-9 <= th <= 1.10 + 1e-9 else "boundary", tru, k, None, [a.panel, len(truths)]))
    for rep in range(a.reps):
        for kind, key in (("ipt_total", "ipt"), ("qmc_total", "qmc"), ("hf_total", "hf"), ("hf2_total", "hf2")):
            truths.append((kind, ref, idx[key], 1.0, [a.panel, 1000 + rep]))          # same instrument and noise per rep

    def draw(rng, r_cf=None):                               # scripts/real_synth.py distortions
        q = nuisance_off()
        sgn = lambda: rng.choice([-1.0, 1.0])
        q.update(V_cnp=p["V_cnp"] + rng.uniform(-1, 1), dV_per_nu=p["dV"] * (1 + rng.uniform(-0.04, 0.04)),
                 dE0=rng.uniform(-1.5, 1.5), gamma_tip=rng.uniform(-0.5, 0.5), T_exp=p["T_K"], V_mod=p["V_mod"],
                 sigma_E=rng.uniform(0, 2), sigma_nu=rng.uniform(0, 0.03),
                 r_cf=rng.uniform(0, 0.3) if r_cf is None else r_cf,
                 kappa=sgn() * 0.15 * rng.uniform(0.7, 1.3), c1=sgn() * 1e-3 * rng.uniform(0.7, 1.3),
                 c2=sgn() * 5e-6 * rng.uniform(0.7, 1.3), noise_white=0.035, noise_floor=0.012, noise_pink=0.01,
                 col_jitter=0.05, p_glitch=0.02, current_noise=0.005)
        return q

    maps, recs = [], []
    for kind, L, k, r_cf, sd in truths:
        rng = np.random.default_rng(np.random.SeedSequence([SEED_SIM] + sd))
        q = draw(rng, r_cf)
        with np.errstate(over="ignore"):
            pe = make_pseudo(L.cascade(k), q, Grid(bias, gate), rng, max_nu_gap=0.151, clip_gate=False)
        maps.append(pe["didv"])
        it = L.items[k]
        recs.append(dict(kind=kind, name=it["name"], truth=[it["theta"], it["eps"], it["w0w1"]], est={}))
    XB = np.stack(maps)
    lab = blocks(nu_nom, CONFIG["block_nu"])
    kinds = np.array([r["kind"] for r in recs])
    use = {"plain": np.arange(len(recs)), "proj_all": np.arange(len(recs)), "plac_all": np.arange(len(recs)),
           "proj_hf": np.where(np.isin(kinds, ["ipt_total", "qmc_total"]))[0],
           "plac_hf": np.where(np.isin(kinds, ["ipt_total", "qmc_total"]))[0],
           "proj_q": np.where(np.isin(kinds, ["ipt_total", "hf_total", "hf2_total"]))[0],
           "plac_q": np.where(np.isin(kinds, ["ipt_total", "hf_total", "hf2_total"]))[0]}
    timing = {}
    for name, sel in use.items():
        t0 = time.perf_counter()
        r = fit_proj(lib, S, XB[sel], make_dirs(ref, idx, S, name), device=a.device, topk=8)
        for b, i in enumerate(sel):
            recs[i]["est"][name] = estimate(r["tk_col"][:, b], labels, lab, 500, SEED_BOOT_SIM)
        timing[name] = round(time.perf_counter() - t0, 1)
        print(p["key"], name, len(sel), "maps", timing[name], "s", flush=True)
    (out / f"controls_panel{a.panel}.json").write_text(jd(dict(panel=p["key"], n_col=len(gate), n_bias=len(bias), records=recs,
                                                               timing=timing, seeds=[SEED_SIM, SEED_BOOT_SIM], reps=a.reps)))

elif a.cmd == "check":
    from chreal.panels import PANELS, load_panel
    from chreal.library import Library
    from chreal.engine import nearest_index
    from chreal.realfit import CONFIG, select, make_search, blocks, bootstrap, summarise
    from portfit import fit_proj
    lib = Library(); labels = lib.labels(); ref, idx = refs()
    scr = Path(a.scratch)
    rep = dict(columns={}, cpu_refit={})
    for ip, (ds, pn) in enumerate(PANELS):
        p = load_panel(ds, pn)
        bias, gate, X, nu_nom = select(p)
        S = make_search(p, bias, gate)
        V = np.vander((bias - bias.mean()) / (np.ptp(bias) / 2.0), CONFIG["poly_deg"] + 1, increasing=True)
        for name in ("plain", "proj_all", "plac_all"):
            z = np.load(scr / f"real_{ds}_{pn}_{name}.npz")
            dirs = make_dirs(ref, idx, S, name)
            worst = 0.0
            for k in np.argsort(z["total"])[:3]:                       # three best cascades, winning configuration
                v, g, s = (int(x) for x in z["tk_cfg"][k, 0])
                sE, r = S.variants[v]
                rows = lib.rows(k, S.T_K, S.V_mod, sE, r)
                nu = lib.items[k]["nu"]
                ir = nearest_index(nu, (gate - S.maps[g, 0]) / S.maps[g, 1])
                D = [] if dirs is None else dirs(nu, sE, r)
                m = np.empty(len(gate))
                for j in range(len(gate)):
                    sh = S.shifts[s, 0] + S.shifts[s, 1] * nu[ir[j]]
                    t = np.interp(bias - sh, lib.w, rows[ir[j]])
                    Z = np.column_stack([V] + [np.interp(bias - sh, lib.w, d[ir[j]]) for d in D])
                    x = X[:, j]
                    xr = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
                    tr = t - Z @ np.linalg.lstsq(Z, t, rcond=None)[0]
                    rho = float(xr @ tr / (np.linalg.norm(xr) * np.linalg.norm(tr)))
                    m[j] = 1.0 - max(0.0, rho) ** 2
                worst = max(worst, float(np.max(np.abs(m - z["tk_col"][k, 0]))),
                            abs(float(m.mean()) - float(z["total"][k])))
            rep["columns"][f"{ds}/{pn}/{name}"] = worst
        if str(ip) in a.cpu_panels.split(","):                         # full NumPy float64 refit of the projected fit
            t0 = time.perf_counter()
            r = fit_proj(lib, S, X, make_dirs(ref, idx, S, "proj_all"), device=None, topk=CONFIG["topk"])
            freq, _ = bootstrap(r["tk_col"][:, 0], blocks(nu_nom, CONFIG["block_nu"]), CONFIG["n_boot"], CONFIG["seed"])
            s = summarise(labels, freq, r["tk_tot"][:, 0, 0])
            z = np.load(scr / f"real_{ds}_{pn}_proj_all.npz")
            rep["cpu_refit"][f"{ds}/{pn}"] = dict(mean_cpu_float64=s["mean"], seconds=time.perf_counter() - t0,
                                                  max_abs_total_diff=float(np.max(np.abs(r["tk_tot"][:, 0, 0] - z["total"]))))
        print(ds, pn, "checked", flush=True)
    rep["max_column_diff"] = max(rep["columns"].values())
    (out / "second_computation.json").write_text(jd(rep))
    print(jd(rep))

elif a.cmd == "analyze":
    exec(open(Path(__file__).resolve().parent / "analyze.py").read())
