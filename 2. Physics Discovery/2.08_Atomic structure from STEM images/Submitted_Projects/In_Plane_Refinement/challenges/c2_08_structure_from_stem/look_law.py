"""Transfer function of the probe, exponent of Z and noise, measured on training crystals with known structure (400 of the reference part)."""
import numpy as np
from multiprocessing import Pool
from solve import *
D, _ = split(); FIT = True
def one(i):
    d = D[i]; img = d["img"].astype(float); im = Image(img); P = peaks(img); C = cells(P, lat2(d["abc"], d["ang"][2]), .02, .1)
    if not len(C): return None
    best = None
    w = np.array([[zr(e)[0] ** 1.8 for e in d["el"]]])
    for L in C[:40]:
        h, g, c, left = im.harmonics(L)
        s, t = place(h, g, c, d["x"][None, :, :2], w)
        if best is None or s[0] > best[0]: best = (s[0], L, h, g, c, left, t[0])
    s, L, h, g, c, left, t = best
    if s < .97: return None
    # sharper origin, then ratio coefficient / structure factor for several exponents
    out = {}
    for p in (1.3, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.2):
        w1 = np.array([zr(e)[0] ** p for e in d["el"]]); f = lambda t: np.exp(-2j * np.pi * h @ (d["x"][:, :2] + t).T) @ w1
        o = least_squares(lambda t: (lambda m: np.r_[(c - m * (m.conj() @ c).real / (abs(m) ** 2).sum()).real, (c - m * (m.conj() @ c).real / (abs(m) ** 2).sum()).imag])(f(t) * amp(g)), t)
        M = f(o.x); out[p] = (np.hypot(*g.T), (c * M.conj()).real / w1.sum(), abs(M) ** 2 / w1.sum() ** 2, c, M / w1.sum())
    if FIT: return i, h, g, c, o.x, left * im.var
    lo = np.percentile(img, [0, 1, 5, 20]); r = img[::2, ::2] - img[1::2, 1::2]; b = (img[::2, ::2] + img[1::2, 1::2]) / 2
    nz = [float(r[(b > a) & (b < a + 12)].std() / 2 ** .5) if ((b > a) & (b < a + 12)).sum() > 200 else np.nan for a in (0, 12, 24, 48, 96, 160)]
    return i, h, g, c, t, left * im.var
if __name__ == "__main__":
    import torch; torch.set_default_dtype(torch.float64)
    with Pool(22) as p: R_ = [r for r in p.map(one, range(len(D))) if r]
    E = sorted({e for r in R_ for e in D[r[0]]["el"]}, key=lambda e: zr(e)[0]); zz = torch.tensor([float(zr(e)[0]) for e in E]); n_ = {e: sum(e in D[r[0]]["el"] for r in R_) for e in E}
    H = max(len(r[1]) for r in R_); K = max(len(D[r[0]]["el"]) for r in R_); B = len(R_); h = np.zeros((B, H, 2)); g = np.ones((B, H)) * 9; c = np.zeros((B, H), complex); x = np.zeros((B, K, 2)); e = np.zeros((B, K), int); m = np.zeros((B, K)); t = np.zeros((B, 2))
    for k, r in enumerate(R_):
        d = D[r[0]]; n, q = len(r[1]), len(d["el"]); h[k, :n], g[k, :n], c[k, :n], x[k, :q], e[k, :q], m[k, :q], t[k] = r[1], np.hypot(*r[2].T), r[3], d["x"][:, :2], [E.index(a) for a in d["el"]], 1, r[4]
    h, g, c, x, e, m, t = map(torch.tensor, (h, g, c, x, e, m, t)); hold = torch.arange(B) % 5 == 0
    G = torch.tensor([.36, .62, .7], requires_grad=True); pw = torch.tensor(1.95, requires_grad=True); el = torch.zeros(len(E), requires_grad=True); t = t.requires_grad_()
    def miss(free):
        f = (pw * torch.log(zz / 40) + (el if free else 0))[e].exp() * m; a = torch.sigmoid(G[2]); T = a * torch.exp(-2 * (np.pi * G[0] * g) ** 2) + (1 - a) * torch.exp(-2 * (np.pi * G[1] * g) ** 2)
        ph = -2 * np.pi * torch.einsum("bhd,bkd->bhk", h, x + t[:, None]); M = T * (f[:, None] * torch.polar(torch.ones_like(ph), ph)).sum(-1); M = torch.where(g < 5, M, 0)
        s = (M.conj() * c).real.sum(1) / (M.abs() ** 2).sum(1); return ((c - s[:, None] * M).abs() ** 2).sum(1) / (c.abs() ** 2).sum(1)
    for free in (False, True):
        o = torch.optim.Adam([G, pw, t] + ([el] if free else []), .004)
        for it in range(700):
            q = miss(free); l = torch.clamp(q, max=.02)[~hold].mean() + torch.clamp(q, max=.02)[hold].mean() * 0 + (1e-5 * (el ** 2).sum() if free else 0); o.zero_grad(); l.backward(); o.step()
        q = miss(free).detach(); print("free element factors" if free else "power law", "G", G.detach().numpy().round(4), "weight", round(float(torch.sigmoid(G[2])), 4), "p %.3f" % pw, "unexplained median %.5f mean %.5f held-out median %.5f" % (q.median(), q.mean(), q[hold].median()), B)
    print({a: (round(float(v), 3), n_[a]) for a, v in zip(E, el)})
    bad = [(D[R_[k][0]]["id"][:16], round(float(q[k]), 3)) for k in q.argsort(descending=True)[:8]]; print("worst", bad)
    json.dump(dict(s1=float(G[0]), s2=float(G[1]), a=float(torch.sigmoid(G[2])), p=float(pw), el={a: float(v) for a, v in zip(E, el)}), open("law.json", "w"))
