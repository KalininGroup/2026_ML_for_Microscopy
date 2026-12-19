"""Where does the fitted twin still differ from the mystery recordings? For each recording: mean square residual, the same after averaging (structure would stay above 1), and by rows and columns."""
from twin import *
q = json.load(open(OUT + "mystery-A.json"))["values"]; obs = dict(tem=np.load(D + "tem_focal_series.npz")["images"], diff=np.load(D + "diffraction_au.npz")["pattern"][None], stem=np.load(D + "stem_haadf_sto.npz")["image"][None]); z = render(q)
def show(name, o, s):
    for w in o:
        for k, r in enumerate(residual(s[w], o[w].astype(float))):
            n = r.shape[0] // 4 * 4; b = r[:n, :n].reshape(n // 4, 4, n // 4, 4).mean((1, 3)) * 4
            print(name, w, k, "counts %.1f | ms %.3f (chance +- %.3f) | 4x4 blocks %.3f | rows %.2f cols %.2f | mean %.3f max %.1f" % (o[w][k].mean(), (r ** 2).mean(), (2 / r.size) ** .5, (b ** 2).mean(), (r.mean(1) ** 2).mean() * r.shape[1], (r.mean(0) ** 2).mean() * r.shape[0], r.mean(), abs(r).max()))
show("mystery", obs, z); rng = np.random.default_rng(1); show("twin   ", {k: rng.poisson(v) for k, v in z.items()}, z)
print("dtype", {k: v.dtype for k, v in obs.items()}, "whole numbers", {k: bool((v == np.round(v)).all()) for k, v in obs.items()})
s = obs["stem"][0]; m = z["stem"][0] * s.mean() / z["stem"][0].mean()
for a, b in zip(np.quantile(m, np.linspace(0, .9, 6)), np.quantile(m, np.linspace(.1, 1, 6))): i = (m >= a) & (m <= b); print("expected %6.1f: mean difference %+.2f, variance / mean %.3f" % (m[i].mean(), (s - m)[i].mean(), ((s - m)[i] ** 2).mean() / m[i].mean()))
