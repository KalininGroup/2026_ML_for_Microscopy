"""Rod-query variants on saved tiles. usage: rodvars.py <seed...>"""
import math
import sys

sys.path.insert(0, "<repo>/results/factory_runs/1218-060427_find_particles_X21/lab/find_particles")
import offline

SK = "<repo>/results/factory_runs/1218-060427_find_particles_X21/loop1/find_particles/try1/skill.py"
mod = offline.load_mod(SK)
base = dict(D_TOL=mod.D_TOL, ASPECT_SCATTER=mod.ASPECT_SCATTER, FORESHORTENING=mod.FORESHORTENING,
            ROD_ELONGATION=mod.ROD_ELONGATION, DEPTH_FACTOR=mod.DEPTH_FACTOR)
VARS = {
    "base": {},
    "D1.1": dict(D_TOL=1.1),
    "D1.15": dict(D_TOL=1.15),
    "A1.4": dict(ASPECT_SCATTER=1.4),
    "A1.6": dict(ASPECT_SCATTER=1.6),
    "FS1.0": dict(FORESHORTENING=1.0),
    "FS.8": dict(FORESHORTENING=0.8),
    "D1.1A1.4": dict(D_TOL=1.1, ASPECT_SCATTER=1.4),
}
seeds = [int(s) for s in sys.argv[1:]]
for name, kv in VARS.items():
    for k, v in base.items():
        setattr(mod, k, kv.get(k, v))
    out = []
    tot = 0.0
    for s in seeds:
        f1, tp, nf, nt, dt, res, d = offline.run_seed(mod, s)
        mg = tp - 0.3 * (nf + nt)
        tot += mg
        out.append("%d: F1 %.3f m %d f %d t %d marg %+.1f" % (s, f1, tp, nf, nt, mg))
    print("%-9s tot %+6.1f | %s" % (name, tot, " | ".join(out)), flush=True)
