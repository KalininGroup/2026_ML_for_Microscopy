"""Mismatch ladder: do estimates, uncertainties and warning signs transfer when the physics leaves the library?

Every IPT template is rendered through the public forward model in the field of view of a real panel, once as is
(in-library) and under graded perturbations that the 86-cascade library cannot represent:
  escale      A(w) -> A(w/s)/s                       wrong interaction/energy scale
  phasym      electron side scaled by 1+a, hole side by 1-a   particle-hole asymmetry (the library is mirrored)
  nuwarp      nu -> nu + b sin(2 pi nu)              window edges and resets move, integer fillings stay
  sideweight  A(w) -> A(w) (1 + g min(|w|/30 meV, 1))        weight moves from the pinned peak to the side branches
Nuisances and noise seeds are shared by all arms of a template (paired counterfactuals; the template is the unit).
Reference truths (one physical reference each, reported separately): real off-grid tbg-ipt runs and CT-QMC maps.

Each map is fitted with the registered estimator (chreal.realfit.CONFIG) on the full field of view and on two
training folds (alternating 0.5-wide filling blocks, 0.1 buffer); held-out columns are scored with the cascade and
nuisances selected on the training columns only. Controls: fixed published calibration, official Baseline.

    python scripts/mismatch_ladder.py --fov 0 --phase dev --templates 24      # pilot
    python scripts/mismatch_ladder.py --fov 0 --phase confirm --part 0/4      # confirmatory, resumable parts
"""
import os
import argparse, json, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from cascade_hunters._pseudoexp import TheoryCascade
from chreal.panels import PANELS, load_panel
from chreal.library import Library, load_qmc, load_run_npz, mirror
from chreal.engine import fit_maps, fit_maps_multi, decode
from chreal.realfit import CONFIG, select, make_search, blocks, estimate

DOSES = {"escale": (1.05, 1.1, 1.2, 1.4), "phasym": (0.05, 0.1, 0.2, 0.4), "nuwarp": (0.02, 0.04, 0.08, 0.12),
         "sideweight": (0.5, 1.0, 2.0, 4.0)}
SEEDS = {"dev": 20261701, "confirm": 20261702}
ap = argparse.ArgumentParser()
ap.add_argument("--fov", type=int, default=0); ap.add_argument("--phase", choices=list(SEEDS), default="dev")
ap.add_argument("--templates", type=int, default=0); ap.add_argument("--part", default="0/1")
ap.add_argument("--noise", default="1,2"); ap.add_argument("--n-ref", type=int, default=6)
ap.add_argument("--n-boot", type=int, default=300); ap.add_argument("--out", default="results/ladder")
ap.add_argument("--cpu", action="store_true"); ap.add_argument("--batch", type=int, default=0)
ap.add_argument("--scope", choices=["grid","reference","both"], default="grid")
ap.add_argument("--offgrid", default="results/real/offgrid,results/solver/ladder")
a = ap.parse_args()
part, nparts = (int(x) for x in a.part.split("/"))
t0 = time.perf_counter()
p = load_panel(*PANELS[a.fov])
bias, gate, _, nu_nom = select(p)
S = make_search(p, bias, gate)
Sfix = make_search(p, bias, gate, fixed_calibration=True)
lib = Library()
labels = lib.labels()
W = lib.w


def scale_rows(A, s):
    return np.array([np.interp(W / si, W, row, left=0.0, right=0.0) / si for row, si in zip(A, np.broadcast_to(s, len(A)))])


def perturb(it, fam, d):
    nu, Af, Ac = it["nu"], it["Af"], it["Ac"]
    if fam == "escale":
        Af, Ac = scale_rows(Af, d), scale_rows(Ac, d)
    elif fam == "phasym":
        s = 1.0 + d * np.sign(nu)
        Af, Ac = scale_rows(Af, s), scale_rows(Ac, s)
    elif fam == "nuwarp":
        nu = nu + d * np.sin(2 * np.pi * nu)
    elif fam == "sideweight":
        f = 1.0 + d * np.minimum(np.abs(W) / 30.0, 1.0)
        Af, Ac = Af * f, Ac * f
    return TheoryCascade(W, nu, Af, Ac, {})


def ref_items():
    """Reference truths: (name, kind, truth-or-None, nu, Af, Ac). Parameters of QMC variants are not scored."""
    out = []
    # Fixed order also fixes the seed attached to every physical reference.
    # Shared working directories may gain new runs. Read only the five
    # specific files selected for this balanced reference rerun.
    sources = [["ipt_105_55_08_operator", "ipt_105_60_08"],
               ["ipt_103_60_80", "ipt_105_60_85", "ipt_107_60_80"]]
    for d, group in zip(a.offgrid.split(","), sources, strict=True):
        for name in group:
            f = Path(d) / (name + ".npz")
            tok = f.stem.replace("_operator", "").split("_")[1:4]          # theta x100, eps x10, w0/w1 x10 or x100
            pt = dict(theta=int(tok[0]) / 100, eps=int(tok[1]) / 10, w0w1=int(tok[2]) / (100 if int(tok[2]) >= 50 else 10))
            try:
                nu, w, Af, Ac = load_run_npz(f)
            except Exception as e:
                print("skip", f, type(e).__name__, e)
                continue
            Af = np.array([np.interp(W, w, x) for x in Af]); Ac = np.array([np.interp(W, w, x) for x in Ac])
            nu, (Af, Ac) = mirror(nu, [Af, Ac])
            truth = [pt["theta"], pt["eps"], pt["w0w1"]]
            out.append((f"offgrid:{f.stem}", "ipt-offgrid", truth, nu, Af, Ac))
            if abs(pt["theta"] - 1.05) < 1e-9 and abs(pt["eps"] - 6.0) < 1e-9 and abs(pt["w0w1"] - 0.8) < 1e-9:
                out.append((f"offgrid-total:{f.stem}", "ipt-offgrid-total", truth, nu, Af + Ac, np.zeros_like(Ac)))
    for which, name in (("cascade_plot_2", "qmc-plain"), ("cascade_plot_3", "qmc-strain0.15-relaxed")):
        try:
            nu, w, A = load_qmc(which)
            A = np.array([np.interp(W, w, x, left=x[0], right=x[-1]) for x in A])
            out.append((name, "ct-qmc", [1.05, 6.0, 0.8] if which == "cascade_plot_2" else None, nu, A, np.zeros_like(A)))
        except Exception as e:
            print("skip", which, type(e).__name__, e)
    return out


def draw(rng):
    q = nuisance_off()
    sg = lambda: rng.choice([-1.0, 1.0])
    q.update(V_cnp=p["V_cnp"] + rng.uniform(-1, 1), dV_per_nu=p["dV"] * (1 + rng.uniform(-0.04, 0.04)),
             dE0=rng.uniform(-1.5, 1.5), gamma_tip=rng.uniform(-0.5, 0.5), T_exp=p["T_K"], V_mod=p["V_mod"],
             sigma_E=rng.uniform(0, 2), sigma_nu=rng.uniform(0, 0.03), r_cf=rng.uniform(0, 0.3),
             kappa=sg() * 0.15 * rng.uniform(0.7, 1.3), c1=sg() * 1e-3 * rng.uniform(0.7, 1.3),
             c2=sg() * 5e-6 * rng.uniform(0.7, 1.3), p_glitch=0.02, current_noise=0.005)
    return q


def render(job):
    """One map. Nuisance seed depends on the truth only, noise seed on (truth, noise level): paired across arms."""
    kind, key, fam, dose, noise = job
    if kind == "grid":
        cas = perturb(lib.items[key], fam, dose)
    else:
        _, _, _, nu, Af, Ac = REFS[key[0]]
        cas = TheoryCascade(W, nu, Af, Ac, {})
    tag = key if kind == "grid" else 1000 + 50 * key[0] + key[1]
    q = draw(np.random.default_rng([SEEDS[a.phase], a.fov, tag, 0]))
    if kind == "ref" and REFS[key[0]][1] in ("ct-qmc", "ipt-offgrid-total"):
        q["r_cf"] = 1.0
    q.update(noise_white=0.035 * noise, noise_floor=0.012 * noise, noise_pink=0.01 * noise, col_jitter=0.05 * noise)
    with np.errstate(over="ignore"):
        pe = make_pseudo(cas, q, Grid(bias, gate), np.random.default_rng([SEEDS[a.phase], a.fov, tag, 1 + int(noise)]),
                         max_nu_gap=0.3, clip_gate=False)
    return pe["didv"].astype(np.float32), {k: float(q[k]) for k in ("V_cnp", "dV_per_nu", "dE0", "gamma_tip", "sigma_E", "r_cf")}


REFS = ref_items() if a.scope != "grid" else []
if REFS:
    assert len(REFS) == len(set(z[0] for z in REFS)) == 8
    assert REFS[-2][0] == "qmc-plain"
elif a.scope != "grid":
    raise ValueError("Missing canonical reference set")
noise_levels = [float(x) for x in a.noise.split(",")]
tmpl = list(range(len(lib)))
if a.templates:                                   # pilot subset, balanced over the list
    tmpl = tmpl[:: max(1, len(lib) // a.templates)][: a.templates]
jobs = [("grid", k, fam, d, nz) for k in tmpl for nz in noise_levels
        for fam, d in [(None, 0.0)] + [(f, d) for f in DOSES for d in DOSES[f]]]
if a.scope == "reference": jobs = []
jobs += [("ref", (i, r), None, 0.0, nz) for i in range(len(REFS)) for r in range(a.n_ref) for nz in noise_levels]
jobs = jobs[part::nparts]

# folds: alternating 0.5-wide filling blocks with a 0.1 buffer on each side of every block boundary
x = (nu_nom + CONFIG["nu_max"]) / 0.5
blk = np.floor(x).astype(int)
buf = np.minimum(x - np.floor(x), np.ceil(x) - x) * 0.5 < 0.1
fold = np.where(buf, -1, blk % 2)
Wsets = np.stack([np.ones(len(nu_nom)), (fold == 0).astype(float), (fold == 1).astype(float)])
lab = blocks(nu_nom, CONFIG["block_nu"])
loco_floor = np.array(json.loads(Path(f"results/real/synth/{p['key'].replace('/', '_')}_summary.json").read_text())["loco"]["mean_est"]["rms"])
bounds = dict(dE0=(S.shifts[:, 0].min(), S.shifts[:, 0].max()), gamma_tip=(S.shifts[:, 1].min(), S.shifts[:, 1].max()),
              V_cnp=(S.maps[:, 0].min(), S.maps[:, 0].max()), dV_per_nu=(S.maps[:, 1].min(), S.maps[:, 1].max()))

with get_context("fork").Pool(2) as pool:          # CPU rendering before any CUDA context exists
    rendered = pool.map(render, jobs, chunksize=16)
t_gen = time.perf_counter() - t0
from cascade_hunters.baseline import Baseline, DV
with np.errstate(over="ignore"):
    base = Baseline(bias=bias)
dev = None if a.cpu else tuple(map(int, os.environ.get('DEVICES','0,1,2,3').split(',')))
B = a.batch or max(1, 4000 // len(gate))
recs, t_fit = [], 0.0
for lo in range(0, len(jobs), B):
    X = np.stack([r[0] for r in rendered[lo:lo + B]]).astype(float)
    t = time.perf_counter()
    R = fit_maps_multi(lib, S, X, Wsets, devices=dev, topk=8)
    F = fit_maps(lib, Sfix, X, devices=dev, topk=1)
    t_fit += time.perf_counter() - t
    for b in range(len(X)):
        kind, key, fam, dose, noise = jobs[lo + b]
        truth = labels[key].tolist() if kind == "grid" else REFS[key[0]][2]
        tk = R["tk_col"][:, 0, b]                                       # (n_cas, K, n_col) full fit
        e = estimate(tk, labels, lab, a.n_boot, 7)
        kbest = int(np.argmin(R["tk_tot"][:, 0, b, 0]))
        nz = decode(S, R["tk_cfg"][kbest, 0, b, 0])
        on_bound = int(sum(abs(nz[k] - lo_) < 1e-9 or abs(nz[k] - hi_) < 1e-9 for k, (lo_, hi_) in bounds.items())
                       + (nz["sigma_E"] >= max(CONFIG["sigma_E"]) - 1e-9))
        held, train, th_f = [], [], []
        for f in (1, 2):                                                # train on fold f-1, validate on the other
            c = int(np.argmin(R["tk_tot"][:, f, b, 0]))
            val = Wsets[3 - f] > 0
            held.append(float(R["tk_col"][c, f, b, 0][val].mean())); train.append(float(R["tk_tot"][c, f, b, 0]))
            th_f.append(labels[c].tolist())
        rec = dict(kind=kind, family=fam or ("in-library" if kind == "grid" else REFS[key[0]][0]), dose=dose, noise=noise,
                   template=int(key) if kind == "grid" else None, ref_kind=None if kind == "grid" else REFS[key[0]][1],
                   truth=truth, est=e["mean"], sd_boot=e["sd_boot"], best=e["best"], misfit=e["best_misfit"],
                   heldout=float(np.mean(held)), gap=float(np.mean(held) - np.mean(train)), fold_best=th_f,
                   on_bound=on_bound, fixed_best=labels[int(np.argmin(F["tk_tot"][:, b, 0]))].tolist(),
                   fixed_misfit=float(F["tk_tot"][:, b, 0].min()))
        bl = base.predict(X[b], (nu_nom * DV))
        rec["baseline"] = [bl["theta"], bl["eps"], bl["w0w1"]]
        if kind == "grid" and fam is None:
            rec["loco"] = estimate(tk, labels, lab, a.n_boot, 7, exclude=int(key))["mean"]
        if kind == "ref": rec["replicate"] = int(key[1])
        recs.append(rec)
    print(f"{lo + len(X)}/{len(jobs)} maps, fit {t_fit:.0f} s", flush=True)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
name = f"{a.phase}_fov{a.fov}_part{part}of{nparts}.json"
(out / name).write_text(json.dumps(dict(
    panel=p["key"], phase=a.phase, seed=SEEDS[a.phase], n_maps=len(jobs), refs=[(r[0], r[1], r[2]) for r in REFS],
    loco_floor=loco_floor.tolist(), folds=dict(train0=int(Wsets[1].sum()), train1=int(Wsets[2].sum()), buffer=int(buf.sum())),
    search=S.describe(), timing=dict(render_s=round(t_gen, 1), fit_s=round(t_fit, 1), maps_per_min=round(60 * len(jobs) / max(t_fit, 1e-9), 1),
                                     backend="numpy" if a.cpu else "cupy-float32 x4"),
    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), records=recs)))
print("wrote", out / name, "render", round(t_gen, 1), "s fit", round(t_fit, 1), "s", round(60 * len(jobs) / max(t_fit, 1e-9), 1), "maps/min")
