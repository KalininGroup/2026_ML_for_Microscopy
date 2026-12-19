"""How sharp is the agreement around the truth? Cost along each parameter, for an instrument of ours."""
from twin import *
m = scope(); print([s for s in (m.state().get("specimens") or [])][:30]); rng = np.random.default_rng(1); q = {k: float(rng.uniform(*v)) for k, v in LIM.items()}; print(q)
t = time.time(); z = render(q); print("one full set %.2f s" % (time.time() - t)); obs = {k: rng.poisson(v).astype(float) for k, v in z.items()}
D0 = dict(tem=np.load(D + "tem_focal_series.npz")["images"], diff=np.load(D + "diffraction_au.npz")["pattern"][None], stem=np.load(D + "stem_haadf_sto.npz")["image"][None])
for k in z: r = residual(z[k], obs[k]); print(k, "at the truth, mean square residual %.3f" % np.mean(r ** 2))
for p, w in (("CsUnc", "tem"), ("Cc", "tem"), ("dE", "tem"), ("convTEM", "tem"), ("magCal", "tem"), ("magCal", "stem"), ("camLCal", "diff"), ("ellip", "diff"), ("ellipAng", "diff"), ("sourceSize", "stem"), ("scanAspect", "stem"), ("scanShear", "stem"), ("Cc", "stem"), ("dE", "stem"), ("camLCal", "stem"), ("CsUnc", "stem"), ("magCal", "diff"), ("camLCal", "tem"), ("Cc", "diff")):
    R = LIM[p][1] - LIM[p][0]; print(f"{p:11s}{w:5s}", " ".join("%+.3f:%.2f" % (d, np.mean(residual(render({**q, p: q[p] + d * R}, (w,))[w], obs[w]) ** 2)) for d in (-.2, -.05, -.01, .01, .05, .2)))
import itertools
b = {k: m.base[k] for k in LIM}
for w in ("tem", "stem", "diff"): print(w, "mystery against the default instrument", np.mean(residual(render(b, (w,))[w], D0[w]) ** 2).round(2))
