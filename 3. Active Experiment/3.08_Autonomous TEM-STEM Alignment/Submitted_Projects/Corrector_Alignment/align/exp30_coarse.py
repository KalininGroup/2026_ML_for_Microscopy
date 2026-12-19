# can the coarse stage survive a finite source? exp26: E after the 4 coarse rounds goes 14.5 / 52 / 127 / 362
# at source sd 0 / 0.5 / 1 / 2 A. a finite source blurs the speckle shadow, and at 5 counts/px the patch match
# then latches onto noise. variants, coarse stage only, 8 draws (exp26 seeds), E after 4 rounds:
#   base   exp26: 60 nm, step 5 nm, 48 px patches
#   lp2    images low-passed (Gaussian sd 2 px) before matching: drops the noise above what survives the blur
#   lp4    sd 4 px
#   big    96 px patches: more speckle per match
#   step20 step 20 nm instead of 5: the shift to measure grows 4x against the same noise
import sys; sys.path.insert(0, "align")
import numpy as np, measure as M
from scipy.ndimage import gaussian_filter
from concurrent.futures import ProcessPoolExecutor

D = 60
VARIANTS = {"base": (0, 24, 5), "lp2": (2, 24, 5), "lp4": (4, 24, 5), "big": (0, 48, 5), "step20": (0, 24, 20),
            "lp2+step20": (2, 24, 20)}


def episode(args):
    from scope import SimScope
    k, src, name = args
    lp, half, dnm = VARIANTS[name]
    s = SimScope(k, src, 0)
    f = (lambda a: gaussian_filter(a, lp)) if lp else (lambda a: a)
    for r in range(4):
        t1, t2, w = M.match(f(s.ronchigram(D)), f(s.ronchigram(D + dnm)), half=half, up=50)
        c, u = M.fit_robust(t1, t2, dnm * 10, w); c[0] -= D * 10
        s.apply(-c)
    return k, src, name, s.truth_E()


if __name__ == "__main__":
    jobs = [(k, s, v) for v in VARIANTS for s in (0, 0.5, 1, 2) for k in range(8)]
    res = {}
    with ProcessPoolExecutor(6) as ex:
        for k, s, v, E in ex.map(episode, jobs):
            res.setdefault((v, s), []).append(E)
    for v in VARIANTS:
        print(f"{v:11s} " + "  ".join(f"src {s:3}: median E {np.median(res[(v, s)]):6.1f}" for s in (0, 0.5, 1, 2)), flush=True)
