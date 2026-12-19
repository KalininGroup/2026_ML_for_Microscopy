"""Layer C of the transfer study (theory only): does a correction learned at 46.4 K remove the parameter bias with
which the IPT library reads the 11.6 K CT-QMC map?

Protocol: results/transfer_model/PREREG_TRANSFER.md, Sections 9 and 14 (A6, A7). Twelve forward-model renderings of
the 11.6 K CT-QMC map per field of view (and, as a specificity control, of the matched IPT total at 11.6 K with the
same instrument draws) are read with the registered estimator through every library of transfer_library.py.

    python scripts/transfer_layerC.py --fov 0 --arm registered     # -> results/transfer_model/layerC_fov0_registered.json
    (fov 0 = Wong survey, 3 = Oh zoom; arms: registered, r0, r03, r1; resumable, one part per library)
"""
import os
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import transfer_common as tc
import transfer_library as tl
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from chreal.panels import PANELS, load_panel
from chreal.engine import fit_maps
from chreal.realfit import CONFIG, select, make_search, blocks, estimate

SEED, N_BOOT = 20261703, 500
ap = argparse.ArgumentParser()
ap.add_argument("--fov", type=int, default=0); ap.add_argument("--arm", choices=list(tl.ARMS), default="registered")
ap.add_argument("--n", type=int, default=12); ap.add_argument("--libraries", default="")
ap.add_argument("--out", default=""); ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()
tag = f"layerC_fov{a.fov}_{a.arm}" + ("" if a.n == 12 else f"_n{a.n}")
out = Path(a.out) if a.out else tc.OUT / f"{tag}.json"
parts = out.with_name(out.stem + "_parts")
stamp = json.loads((tc.OUT / "prereg_stamp.json").read_text())
assert stamp["prereg_sha256"] == tc.sha256(tc.OUT / "PREREG_TRANSFER.md"), "protocol changed after the stamp"

p = load_panel(*PANELS[a.fov])
bias, gate, _, nu_nom = select(p)
S = make_search(p, bias, gate, dict(CONFIG, r_cf=tl.ARMS[a.arm]))
lab = blocks(nu_nom, CONFIG["block_nu"])
fits = tl.load_fits()
specs = tl.library_specs(fits)
if a.libraries:
    specs = {k: specs[k] for k in a.libraries.split(",")}


def draw(rng):
    """Instrument nuisances and noise: the rule of scripts/real_synth.py (`draw`), rendered as a total (r_cf = 1)."""
    q = nuisance_off()
    sgn = lambda: rng.choice([-1.0, 1.0])
    q.update(V_cnp=p["V_cnp"] + rng.uniform(-1, 1), dV_per_nu=p["dV"] * (1 + rng.uniform(-0.04, 0.04)),
             dE0=rng.uniform(-1.5, 1.5), gamma_tip=rng.uniform(-0.5, 0.5), T_exp=p["T_K"], V_mod=p["V_mod"],
             sigma_E=rng.uniform(0, 2), sigma_nu=rng.uniform(0, 0.03), r_cf=1.0,
             kappa=sgn() * 0.15 * rng.uniform(0.7, 1.3), c1=sgn() * 1e-3 * rng.uniform(0.7, 1.3),
             c2=sgn() * 5e-6 * rng.uniform(0.7, 1.3), noise_white=0.035, noise_floor=0.012, noise_pink=0.01,
             col_jitter=0.05, p_glitch=0.02, current_noise=0.005)
    return q


# truths: the same maps for every library and arm (seeds do not depend on either)
ref, k_q, k_i = tl.reference_truths()
maps, recs = [], []
for k in range(a.n):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, a.fov, k]))
    q = draw(rng)
    for kind, kk, r in (("qmc-total-11.6K", k_q, rng), ("ipt-matched-total-11.6K", k_i, np.random.default_rng(np.random.SeedSequence([SEED, a.fov, k, 1])))):
        with np.errstate(over="ignore"):
            pe = make_pseudo(ref.cascade(kk), q, Grid(bias, gate), r, max_nu_gap=0.151, clip_gate=False)
        maps.append(pe["didv"]); recs.append(dict(kind=kind, k=k, nuis={n: float(q[n]) for n in ("V_cnp", "dV_per_nu", "dE0", "gamma_tip", "sigma_E")}))
X = np.stack(maps).astype(float)
map_sha = tc.hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()
sig = dict(common=tc.sha256(HERE / "transfer_common.py"), library=tc.sha256(HERE / "transfer_library.py"), layer=tc.sha256(Path(__file__)),
           fov=a.fov, arm=a.arm, n=a.n, maps=map_sha, confirm=tc.sha256(tc.OUT / "confirm.json"))

res = {}
for name, spec in specs.items():
    f = parts / f"{name.replace('@', '_at_')}.json"
    if f.exists() and json.loads(f.read_text())["sig"] == sig:
        res[name] = json.loads(f.read_text())["result"]; continue
    t0 = time.perf_counter()
    lib = tl.corrected_library(spec)
    labels = lib.labels()
    rows = []
    for lo in range(0, len(X), 12):                                  # small batches: memory stays below 1.5 GiB per GPU
        R = fit_maps(lib, S, X[lo:lo + 12], devices=None if a.cpu else tuple(map(int, os.environ.get('DEVICES','0,1,2,3').split(','))), topk=8)
        for b in range(R["tk_col"].shape[1]):
            e = estimate(R["tk_col"][:, b], labels, lab, N_BOOT, SEED)
            rows.append(dict(recs[lo + b], mean=e["mean"], sd_boot=e["sd_boot"], best=e["best"], best_misfit=e["best_misfit"]))
    res[name] = dict(spec=None if spec is None else dict(method=spec[0], x=spec[1]), rows=rows, seconds=round(time.perf_counter() - t0, 1))
    parts.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(dict(sig=sig, result=res[name]))); tmp.replace(f)
    print(name, "done in", res[name]["seconds"], "s", flush=True)

summary = {}
for name, r in res.items():
    summary[name] = {}
    for kind in ("qmc-total-11.6K", "ipt-matched-total-11.6K"):
        m = np.array([x["mean"] for x in r["rows"] if x["kind"] == kind]); b = np.array([x["best"] for x in r["rows"] if x["kind"] == kind])
        mis = np.array([x["best_misfit"] for x in r["rows"] if x["kind"] == kind])
        summary[name][kind] = dict(n=len(m), median=np.median(m, 0).round(4).tolist(), q25=np.quantile(m, 0.25, 0).round(4).tolist(),
                                   q75=np.quantile(m, 0.75, 0).round(4).tolist(), min=m.min(0).round(4).tolist(), max=m.max(0).round(4).tolist(),
                                   median_best=np.median(b, 0).round(4).tolist(), median_misfit=round(float(np.median(mis)), 4),
                                   within_theta_0p02_and_eps_1=bool(abs(np.median(m[:, 0]) - 1.05) <= 0.02 + 1e-9 and abs(np.median(m[:, 1]) - 6.0) <= 1.0 + 1e-9))
out.write_text(json.dumps(dict(protocol=stamp["prereg_sha256"], panel=p["key"], fov=a.fov, arm=a.arm, r_cf=list(tl.ARMS[a.arm]), n=a.n, seed=SEED,
                               n_boot=N_BOOT, search=S.describe(), sig=sig, fits={str(T): v for T, v in fits.items()}, summary=summary, libraries=res,
                               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1))
for name in res:
    for kind in ("qmc-total-11.6K", "ipt-matched-total-11.6K"):
        s = summary[name][kind]
        print(f"{p['key']:24s} {a.arm:10s} {name:10s} {kind:24s} median theta/eps/w {s['median']} IQR eps [{s['q25'][1]}, {s['q75'][1]}] misfit {s['median_misfit']} ok {s['within_theta_0p02_and_eps_1']}")
