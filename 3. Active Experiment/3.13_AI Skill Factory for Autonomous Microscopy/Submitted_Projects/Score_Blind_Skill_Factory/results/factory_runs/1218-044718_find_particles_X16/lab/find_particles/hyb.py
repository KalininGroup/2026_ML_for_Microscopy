"""Offline test of a hybrid compact detector (blob detector + outline detector) on saved tiles."""
import sys, math
import numpy as np
from scipy import ndimage as ndi
import harness

TRY0 = "<repo>/results/factory_runs/1218-044718_find_particles_X16/loop1/find_particles/try0/skill.py"


def make(mode, close_nm=12.0, k_out=2.0, big_nm=30.0, corr=1.0):
    mod = harness.load_mod(TRY0)
    orig_blob = mod._detect
    orig_out = mod._detect_outline
    mod.OUTLINE_MIN_PX = 0.0          # force the compact branch for every compact query

    def det_out_only(x, px, lo_nm, k=k_out, close_nm_=close_nm):
        return orig_out(x, px, lo_nm, k=k, close_nm=close_nm_)

    def hybrid(x, px, lo_nm, k=k_out, close_nm_=close_nm):
        pxn = px * 1e9
        blobs = orig_blob(x, px)
        outs = orig_out(x, px, lo_nm, k=k, close_nm=close_nm_)
        # outline bodies: (row, col, area, l, w, fill, depth); area-equivalent diameter
        keep = []
        big = []
        for o in outs:
            eqd = math.sqrt(4.0 * o[2] / math.pi)
            if eqd >= big_nm:
                big.append((o[0], o[1], o[2] * corr * corr, o[3] * corr, o[4] * corr) + tuple(o[5:]))
            # small outline bodies are not used
        for b in blobs:
            inside = False
            for o in big:
                if math.hypot(b[0] - o[0], b[1] - o[1]) * pxn < 0.5 * math.sqrt(4.0 * o[2] / math.pi):
                    inside = True
                    break
            if not inside:
                keep.append(b)
        return keep + big

    if mode == "out":
        mod._detect_outline = det_out_only
    elif mode == "hyb":
        mod._detect_outline = hybrid
    elif mode == "base":
        mod.OUTLINE_MIN_PX = 12.0
    return mod


if __name__ == "__main__":
    mode = sys.argv[1]
    kw = {}
    seeds = []
    for a in sys.argv[2:]:
        if "=" in a:
            k, v = a.split("=")
            kw[k] = float(v)
        else:
            seeds.append(int(a))
    mod = make(mode, **kw)
    for s in seeds:
        res, sc, z = harness.run_seed(mod, s)
        print(mode, kw, s, "q", (float(z["lo"]), float(z["hi"]), float(z["a0"]), float(z["a1"])), "true/found/matched/f1 %d %d %d %.3f" % sc, flush=True)
