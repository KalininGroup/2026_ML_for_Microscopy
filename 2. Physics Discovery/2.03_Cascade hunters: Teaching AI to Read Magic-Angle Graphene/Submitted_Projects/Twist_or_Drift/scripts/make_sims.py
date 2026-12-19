"""Labelled simulation sets from the public forward model with fresh, pre-declared seeds.

Inputs (bias, gate, didv, level) and truth are written to separate files so the prediction path never sees labels.
    python scripts/make_sims.py --seed 7001 --per 8  --out work/sims/tune
    python scripts/make_sims.py --seed 9001 --per 20 --out work/sims/hold
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import cascade_hunters as ch
from cascade_hunters._pseudoexp import make_pseudo, Grid
from cascade_hunters._pseudo_set import params_for, PROFILES, LEVELS, label

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--per", type=int, required=True, help="samples per level x profile")
ap.add_argument("--out", required=True)
ap.add_argument("--stress", default="none", choices=["none", "scale1.5", "random-families", "wide-jitter"],
                help="robustness sets outside the generator prior (the stated level stays the nominal one)")
ap.add_argument("--levels", default="easy,medium,hard")
a = ap.parse_args()
FAMS = sorted(PROFILES["mixed"])
out = Path(a.out); (out / "inputs").mkdir(parents=True, exist_ok=True)
names = sorted(r["name"] for r in ch.theory_index())
ss = np.random.SeedSequence(a.seed)
jobs = [(lev, prof) for lev in a.levels.split(",") for prof in PROFILES for _ in range(a.per)]
children = ss.spawn(len(jobs))
cache, rows = {}, []
for k, ((lev, prof), child) in enumerate(zip(jobs, children)):
    r = np.random.default_rng(child)
    name = names[r.integers(len(names))]
    if name not in cache:
        cache[name] = ch.load_theory(name)
    if a.stress == "none":
        p = params_for(PROFILES[prof], LEVELS[lev], r, jitter=(0.7, 1.3))
    elif a.stress == "scale1.5":
        p = params_for(PROFILES[prof], 1.5 * LEVELS[lev], r, jitter=(0.7, 1.3))
    elif a.stress == "wide-jitter":
        p = params_for(PROFILES[prof], LEVELS[lev], r, jitter=(0.3, 1.7))
    else:                                    # each family on with probability 1/2, ignoring the profile
        fams = [f for f in FAMS if r.uniform() < 0.5]
        prof = "random:" + "+".join(f.split()[0] for f in fams)
        p = params_for(fams, LEVELS[lev], r, jitter=(0.7, 1.3))
    pe = make_pseudo(cache[name], p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
    sid = f"sim{a.seed}_{k:04d}"
    np.savez_compressed(out / "inputs" / f"{sid}.npz", bias=pe["bias"].astype(np.float32),
                        gate=pe["gate"].astype(np.float32), didv=pe["didv"].astype(np.float32), level=lev)
    lab = label(name)
    rows.append(dict(id=sid, level=lev, theta=lab["theta"], eps=lab["eps"], w0w1=lab["w0w1"], cascade=name,
                     profile=prof, params=json.dumps(p)))
with open(out / "truth.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} simulations -> {out}")
