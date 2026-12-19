"""K3: off-centre HF / HF2 controls with known angle (see ADDENDUM_K3.md). Calls the frozen portfit.py only.

    python k3.py run --panel g --src SRC --support SUPPORT --inputs K3_DIR --out OUT [--device 1]
    python k3.py summary --out OUT
"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=("run", "summary"))
ap.add_argument("--src"); ap.add_argument("--support"); ap.add_argument("--inputs"); ap.add_argument("--out", required=True)
ap.add_argument("--device", type=int, default=1); ap.add_argument("--panel", type=int, default=0)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
SEED, SEED_BOOT, CENTRE = 912703, 912702, 1.05
VARIANTS = {"plain": None, "proj_all": (("qmc", "hf", "hf2"), False), "plac_all": (("qmc", "hf", "hf2"), True),
            "proj_q": (("qmc",), False), "plac_q": (("qmc",), True)}
jd = lambda o: json.dumps(o, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))

if a.cmd == "run":
    sys.path.insert(0, a.src); sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
    from chreal.panels import PANELS, load_panel
    from chreal.library import Library, add_qmc, add_run
    from chreal.realfit import CONFIG, select, make_search, blocks, estimate
    from portfit import fit_proj, Directions
    p = load_panel(*PANELS[a.panel])                         # geometry and calibration only
    bias, gate, _, nu_nom = select(p)
    S = make_search(p, bias, gate)
    lib = Library(); labels = lib.labels()
    ref = Library(names=[]); s = a.support
    idx = dict(ipt=add_run(ref, f"{s}/temperatures/th105_e06_r8_T116/spectrum.npz", "lmf_ref_11.6K", 1.05, 6.0, 0.8),
               hf=add_run(ref, f"{s}/orbitals/th105_e06_r8_HF_T116/spectrum.npz", "hf_ref_11.6K", 1.05, 6.0, 0.8),
               hf2=add_run(ref, f"{s}/orbitals/th105_e06_r8_HF2_T116/spectrum.npz", "hf2_ref_11.6K", 1.05, 6.0, 0.8),
               qmc=add_qmc(ref))
    tru = Library(names=[])
    mats = sorted({Path(d).name.rsplit("_", 2)[0] for d in glob.glob(f"{a.inputs}/th*_T116")})
    truths = []
    for im, m in enumerate(mats):
        th, ep, ww = int(m[2:5]) / 100.0, int(m.split("_")[1][1:]) * 1.0, int(m.split("_")[2][1:]) / 10.0
        for field in ("HF", "HF2"):
            f = f"{a.inputs}/{m}_{field}_T116/spectrum.npz"
            truths.append((field, add_run(tru, f, f"{m}_{field}", th, ep, ww), im))
    maps, recs = [], []
    for field, k, im in truths:
        rng = np.random.default_rng(np.random.SeedSequence([SEED, a.panel, im]))
        q = nuisance_off()
        sgn = lambda: rng.choice([-1.0, 1.0])
        q.update(V_cnp=p["V_cnp"] + rng.uniform(-1, 1), dV_per_nu=p["dV"] * (1 + rng.uniform(-0.04, 0.04)),
                 dE0=rng.uniform(-1.5, 1.5), gamma_tip=rng.uniform(-0.5, 0.5), T_exp=p["T_K"], V_mod=p["V_mod"],
                 sigma_E=rng.uniform(0, 2), sigma_nu=rng.uniform(0, 0.03), r_cf=rng.uniform(0, 0.3) * 0 + 1.0,
                 kappa=sgn() * 0.15 * rng.uniform(0.7, 1.3), c1=sgn() * 1e-3 * rng.uniform(0.7, 1.3),
                 c2=sgn() * 5e-6 * rng.uniform(0.7, 1.3), noise_white=0.035, noise_floor=0.012, noise_pink=0.01,
                 col_jitter=0.05, p_glitch=0.02, current_noise=0.005)
        with np.errstate(over="ignore"):
            maps.append(make_pseudo(tru.cascade(k), q, Grid(bias, gate), rng, max_nu_gap=0.151, clip_gate=False)["didv"])
        it = tru.items[k]
        recs.append(dict(field=field, name=it["name"], truth=[it["theta"], it["eps"], it["w0w1"]],
                         n_fillings=int((it["nu"] >= 0).sum()), est={}))
    XB = np.stack(maps); lab = blocks(nu_nom, CONFIG["block_nu"]); timing = {}
    for name, spec in VARIANTS.items():
        t0 = time.perf_counter()
        dirs = None if spec is None else Directions(ref, idx["ipt"], [(idx[m], "total" if m == "qmc" else "fc") for m in spec[0]],
                                                    S.T_K, S.V_mod, mirror=spec[1])
        r = fit_proj(lib, S, XB, dirs, device=a.device, topk=8)
        for b in range(len(recs)):
            recs[b]["est"][name] = estimate(r["tk_col"][:, b], labels, lab, 500, SEED_BOOT)
        timing[name] = round(time.perf_counter() - t0, 1)
        print(p["key"], name, timing[name], "s", flush=True)
    (out / f"k3_panel{a.panel}.json").write_text(jd(dict(panel=p["key"], records=recs, timing=timing, seeds=[SEED, SEED_BOOT])))
else:
    C = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(out / "k3_panel*.json")))]
    S_ = dict(geometries=[c["panel"] for c in C], n_geometries=len(C), constant_mae=None, by_variant={})
    R = [r for c in C for r in c["records"]]
    t = np.array([r["truth"][0] for r in R])
    S_["n_maps"] = len(R); S_["constant_mae"] = float(np.abs(CENTRE - t).mean())
    for v in VARIANTS:
        e = np.array([r["est"][v]["mean"][0] for r in R])
        row = dict(mae=float(np.abs(e - t).mean()), slope=float(np.polyfit(t, e, 1)[0]), bias_low_side=float((e - t)[t < CENTRE].mean()),
                   bias_high_side=float((e - t)[t > CENTRE].mean()), mean_estimate_low=float(e[t < CENTRE].mean()),
                   mean_estimate_high=float(e[t > CENTRE].mean()), mae_eps=float(np.mean([abs(r["est"][v]["mean"][1] - r["truth"][1]) for r in R])),
                   mean_best_misfit=float(np.mean([r["est"][v]["best_misfit"] for r in R])))
        for fld in ("HF", "HF2"):
            m = np.array([r["field"] == fld for r in R])
            row[f"mae_{fld}"] = float(np.abs(e - t)[m].mean()); row[f"slope_{fld}"] = float(np.polyfit(t[m], e[m], 1)[0])
        row["mae_by_geometry"] = {c["panel"]: float(np.mean([abs(r["est"][v]["mean"][0] - r["truth"][0]) for r in c["records"]])) for c in C}
        S_["by_variant"][v] = row
    B = S_["by_variant"]
    S_["gate_G4"] = bool(B["proj_all"]["mae"] < B["plain"]["mae"] and B["proj_all"]["mae"] < B["plac_all"]["mae"]
                         and B["proj_all"]["mae"] < S_["constant_mae"] and B["proj_all"]["slope"] >= 0.75)
    S_["gate_G4_parts"] = dict(below_plain=bool(B["proj_all"]["mae"] < B["plain"]["mae"]), below_placebo=bool(B["proj_all"]["mae"] < B["plac_all"]["mae"]),
                               below_constant=bool(B["proj_all"]["mae"] < S_["constant_mae"]), slope_at_least_0p75=bool(B["proj_all"]["slope"] >= 0.75))
    (out / "k3_summary.json").write_text(jd(S_))
    print(jd(S_))
