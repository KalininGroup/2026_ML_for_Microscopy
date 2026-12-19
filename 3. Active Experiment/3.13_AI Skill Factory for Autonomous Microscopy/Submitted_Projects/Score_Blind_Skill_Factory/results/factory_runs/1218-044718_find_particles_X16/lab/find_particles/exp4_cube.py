"""exp4: test the cube formula for filled square silhouettes on saved tiles (offline). usage: exp4_cube.py <skill.py> seeds..."""
import sys, math
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-044718_find_particles_X16/lab/find_particles")
import harness

mod = harness.load_mod(sys.argv[1])
seeds = [int(s) for s in sys.argv[2:]]
orig = mod._classify


def make(fill_min, wpx_min):
    def cls(area, l, w, fill, pxn):
        a = l / max(w, 1e-6)
        npx_w = w / pxn
        if a >= mod.ROD_ELONGATION and fill >= mod.ROD_FILL and npx_w >= 2.0:
            lc = l / mod.FORESHORTENING
            return (1.5 * w * w * lc) ** (1.0 / 3.0), lc / max(w, 1e-6), "rod"
        if fill >= fill_min and npx_w >= wpx_min and a < 1.4:
            return mod.CUBE_D_OVER_SIDE * math.sqrt(area), a, "cube"
        return math.sqrt(4.0 * area / math.pi), a, "sphere"
    return cls


for name, (fm, wm) in {"orig(0.9,6)": (0.9, 6.0), "fill0.85": (0.85, 6.0), "fill0.8": (0.8, 6.0), "fill0.75": (0.75, 6.0), "fill0.7": (0.7, 6.0)}.items():
    mod._classify = make(fm, wm) if name != "orig(0.9,6)" else orig
    out = []
    for s in seeds:
        res, sc, z = harness.run_seed(mod, s)
        out.append("seed %d f1 %.3f (true %d found %d matched %d) kinds %s" % (s, sc[3], sc[0], sc[1], sc[2], res["n_kinds"]))
    print(name, " | ".join(out), flush=True)
