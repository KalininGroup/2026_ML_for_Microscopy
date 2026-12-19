"""Variants of _classify on the saved tiles. usage: variants.py <seed...>"""
import math
import sys

sys.path.insert(0, "<repo>/results/factory_runs/1218-060427_find_particles_X21/lab/find_particles")
import offline

SK = "<repo>/results/factory_runs/1218-060427_find_particles_X21/loop1/find_particles/try1/skill.py"
mod = offline.load_mod(SK)
orig = mod._classify


def make(fill_min, w_min, scale=1.0):
    def cls(area, l, w, fill, pxn):
        a = l / max(w, 1e-6)
        npx_w = w / pxn
        if a >= mod.ROD_ELONGATION and fill >= mod.ROD_FILL and npx_w >= 2.0:
            return orig(area, l, w, fill, pxn)
        if fill >= fill_min and npx_w >= w_min:
            return scale * mod.CUBE_D_OVER_SIDE * math.sqrt(area), a, "cube"
        return scale * math.sqrt(4.0 * area / math.pi), a, "sphere"
    return cls


VARS = {
    "base": orig,
    "cube.8/4": make(0.8, 4.0),
    "cube.7/4": make(0.7, 4.0),
    "cube.75/5": make(0.75, 5.0),
    "scale1.05": make(2.0, 99.0, 1.05),
    "scale1.10": make(2.0, 99.0, 1.10),
}

seeds = [int(s) for s in sys.argv[1:]]
for name, fn in VARS.items():
    mod._classify = fn
    out = []
    for s in seeds:
        f1, tp, nf, nt, dt, res, d = offline.run_seed(mod, s)
        out.append("%d: F1 %.3f m %d f %d t %d marg %+.1f" % (s, f1, tp, nf, nt, tp - 0.3 * (nf + nt)))
    print("%-10s | %s" % (name, " | ".join(out)), flush=True)
