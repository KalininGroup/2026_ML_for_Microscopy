"""Which geometry turns the known structures into the images? Pixel size, axis order and rotation, by cross-correlation (train only)."""
import collections, numpy as np
from data import load
from jarvis.core.specie import atomic_numbers_to_symbols, Specie
D = load("train"); print(len(D), collections.Counter(d["miller"] for d in D).most_common(4), "atoms", np.percentile([len(d["el"]) for d in D], [0, 25, 50, 75, 90, 100]), "a", np.percentile([d["abc"][0] for d in D], [0, 50, 90, 100]), "angles", collections.Counter(tuple(d["ang"].round()) for d in D).most_common(6))
T = load("test"); tr = {d["id"].split("_")[0] for d in D}; trf = {d["formula"] for d in D}; print("test", len(T), "id in train", sum(d["id"].split("_")[0] in tr for d in T), "formula in train", sum(d["formula"] in trf for d in T), "ids", [d["id"] for d in D[:4]])
print("suffix", collections.Counter(d["id"].split("_", 1)[1] for d in D).most_common(5))
def lat(d):
    a, b, _ = d["abc"]; g = np.radians(d["ang"][2]); return np.array([[a, 0], [b * np.cos(g), b * np.sin(g)]])
def render(d, px, sig, p, swap, rot=0.):
    L = lat(d); n = 12; g = np.stack(np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij"), -1).reshape(-1, 2)
    c, s = np.cos(rot), np.sin(rot); Z = np.array([Specie(e).Z for e in d["el"]], float) ** p; im = np.zeros((512, 512))
    P = ((d["x"][:, None, :2] + g[None]) @ L @ np.array([[c, -s], [s, c]]) / px + 256); Z = np.repeat(Z[:, None], len(g), 1)
    P = P[..., ::-1] if swap else P; k = ((P > 0) & (P < 511)).all(-1); q = P[k].round().astype(int); np.add.at(im, (q[:, 0], q[:, 1]), Z[k])
    f = np.fft.fftfreq(512); return np.fft.ifft2(np.fft.fft2(im) * np.exp(-2 * (np.pi * sig / px) ** 2 * (f[:, None] ** 2 + f ** 2))).real
def ncc(im, r):
    """Best normalised correlation of the 256 window of r with the image over shifts."""
    from scipy.signal import fftconvolve as C
    t = im - im.mean(); n = t.size; m = C(r, np.ones((256, 256)), "valid") / n; v = C(r * r, np.ones((256, 256)), "valid") / n - m * m
    c = C(r, t[::-1, ::-1], "valid") / n / np.sqrt(np.maximum(v, 1e-9)) / t.std(); i = np.unravel_index(c.argmax(), c.shape); return c.max(), i
for k in (0, 1, 2, 3, 500, 1000, 1500, 2000, 2500, 3000):
    d = D[k]; im = d["img"].astype(float); best = sorted(((*ncc(im, render(d, px, .4, 1.7, s)), px, s) for px in (.045, .0475, .05, .0525, .055, .1) for s in (False, True)), key=lambda q: -q[0])[:2]
    print(d["id"][:20], d["abc"][:2], d["ang"][2], "max", im.max(), "min", im.min(), [(round(float(b[0]), 3), tuple(int(v) for v in b[1]), b[2], b[3]) for b in best], flush=True)
