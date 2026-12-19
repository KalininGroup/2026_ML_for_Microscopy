"""Follow-up to K3. Matched instrument draws, fresh off-grid material coordinates."""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--design",type=Path,required=True)
ap.add_argument("--extension",required=True)
ap.add_argument("--only",choices=['plain','proj_all','plac_all','proj_q','plac_q'])
ap.add_argument("--src"); ap.add_argument("--support"); ap.add_argument("--inputs"); ap.add_argument("--out", required=True)
ap.add_argument("--device", type=int, default=1); ap.add_argument("--panel", type=int, default=0)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
SEED, SEED_BOOT, CENTRE = 912751, 912702, 1.05
VARIANTS = {"plain": None, "proj_all": (("qmc", "hf", "hf2"), False), "plac_all": (("qmc", "hf", "hf2"), True),
            "proj_q": (("qmc",), False), "plac_q": (("qmc",), True)}
jd = lambda o: json.dumps(o, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))

if __name__=="__main__":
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

    sys.path.insert(0,a.extension)
    from analyze_real import add_grid,eligibility
    import hashlib
    d=json.loads(a.design.read_text())
    assert len(d['labels'])==48 and len(d['eligible'])==47
    tru=Library(names=[])
    truths=[]
    for im in d['eligible']:
        t,e,w=d['labels'][im]
        for field,folder in [('LMF','cube'),('HF2','cube_orbitals'),('HF','third_fields')]:
            key=f'th{t:03d}_e{e:02d}_r{w:02d}'+('' if field=='LMF' else '_'+field)
            path=Path(a.inputs)/folder/key
            if field!='LMF':assert json.loads((path/'projection.json').read_text())['field']==field
            error=add_grid(tru,path,'gpu')
            assert error is None and eligibility(tru.items[-1])['eligible']
            z=tru.items[-1]
            assert np.allclose([z['theta'],z['eps'],z['w0w1']],[t/100.,e/10.,w/100.],atol=1.e-10,rtol=0.)
            truths.append((field,len(tru)-1,im))
    assert len(truths)==141
    print(p['key'],len(truths),'screened',flush=True)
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
        if a.only is not None and name!=a.only:continue
        t0 = time.perf_counter()
        stage=out/f'state{a.panel}_{name}.json'
        if stage.is_file():
            known=json.loads(stage.read_text())
            assert known['seed']==SEED and len(known['trace'])==len(recs)
            for record,pair in zip(recs,known['trace']):
                assert record['name']==pair[0]
                record['est'][name]=pair[1]
            timing[name]=known['seconds']
            continue
        dirs = None if spec is None else Directions(ref, idx["ipt"], [(idx[m], "total" if m == "qmc" else "fc") for m in spec[0]],
                                                    S.T_K, S.V_mod, mirror=spec[1])
        # Split the wider voltage panels into batches to bound the CUDA workspace.
        # Each map is fitted separately. All 141 observations and seeds stay fixed.
        block=47 if a.panel in (1,2) else 141
        for start in range(0,len(recs),block):
            part=out/f'batch{a.panel}_{name}_{start}.json'
            stop=min(start+block,len(recs))
            if not part.exists():
                r = fit_proj(lib, S, XB[start:stop], dirs, device=a.device, topk=8)
                partial=[estimate(r["tk_col"][:, b], labels, lab, 500, SEED_BOOT)for b in range(stop-start)]
                part.with_suffix('.partial').write_text(jd(partial))
                part.with_suffix('.partial').replace(part)
                del r
            for b,value in enumerate(json.loads(part.read_text())):
                recs[start+b]['est'][name]=value
            print(p['key'],name,stop,'of',len(recs),flush=True)
        timing[name] = round(time.perf_counter() - t0, 1)
        stage.with_suffix('.partial').write_text(jd(dict(trace=[[z['name'],z['est'][name]] for z in recs],seconds=timing[name],seed=SEED)))
        stage.with_suffix('.partial').replace(stage)
        print(p["key"], name, timing[name], "s", flush=True)
    if a.only is not None:sys.exit(0)
    doc=dict(panel=p['key'],records=recs,timing=timing,seeds=[SEED,SEED_BOOT],
             protocol=hashlib.sha256(Path(__file__).with_name('SCREENING.md').read_bytes()).hexdigest(),
             model=hashlib.sha256(Path(__file__).with_name('portfit.py').read_bytes()).hexdigest())
    (out/f'panel{a.panel}.json').write_text(jd(doc)+'\n')
