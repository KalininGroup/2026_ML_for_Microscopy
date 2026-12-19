import csv, numpy as np
from multiprocessing import Pool
from origin import *
from dev import D, lab
def power(p, k, m=24):
    w = np.hanning(p.n + 2)[1:-1]; w = np.outer(w, w); a = p.f[k]; P = np.abs(np.fft.fft2((a - (a * w).sum() / w.sum()) * w)) ** 2 / (w * w).sum() - a.mean(); return P
def amp(p, i, j):
    """log power ratio per cell against a blur (even quadratic form in k): what a focus or astigmatism change leaves over."""
    P, Q = power(p, i), power(p, j); ok = p.ok & (p.k > .03); c = p.cell[ok]; m = c.max() + 1; n = np.bincount(c, minlength=m); a, b = np.bincount(c, P[ok], m), np.bincount(c, Q[ok], m)
    na, nb = p.f[i].mean(), p.f[j].mean(); g = (a > na * n) & (b > nb * n) & (n > 8); y = np.log(a[g] / b[g]); w = np.sqrt(n[g])
    X = np.stack([np.ones(m), *(np.bincount(c, q[ok], m) / np.maximum(n, 1) for q in (p.kx ** 2, p.ky ** 2, p.kx * p.ky))], 1)[g]
    s = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]; r = y - X @ s; return np.sqrt((w ** 2 * r ** 2).sum() / (w ** 2).sum()), np.sqrt((w ** 2 * y ** 2).sum() / (w ** 2).sum()), s, int(g.sum())
def one(c):
    z = np.load(f"{D}/{c['file']}"); p = Pair(z["frames"], z["stage_nm"], float(c["pixel_A"])); o = [amp(p, i, j) for i, j in ((0, 1), (1, 2), (2, 3), (3, 4))]
    extra = ""
    if c["specimen"] == "sto":
        d, ((A, na), (B, nb)) = p.spectra(1, 3); r = p.fit(1, 3); ce = r["cells"]; pw = np.bincount(p.cell[p.ok], (np.abs(A) ** 2)[p.ok]); cn = np.bincount(p.cell[p.ok]); q = np.argsort(-pw)
        extra = "  cells by power " + " ".join(f"{pw[k] / cn[k] / na:.1f}:{ce[k]:.2f}" for k in q[::6] if cn[k])
    return c, o, extra
if __name__ == "__main__":
    cs = sorted([c for c in csv.DictReader(open(D + "/cases.csv")) if c["case"] in lab], key=lambda c: (c["specimen"], lab[c["case"]]))
    for c, o, e in Pool(8).imap(one, cs):
        print(f"{lab[c['case']][:6]:6s}", c["case"][5:], c["specimen"], "resid", " ".join(f"{x[0]:.2f}" for x in o), "| total", " ".join(f"{x[1]:.2f}" for x in o), "| blur", " ".join(f"{x[2][1]:.0f},{x[2][2]:.0f},{x[2][3]:.0f}" for x in o), "n", o[2][3]); e and print(e)
