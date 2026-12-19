"""Where does the grey level cross halfway between carbide and matrix, in px from the reference outline? + = outline lies outside the visible edge (mask too wide).
PLATEAU fixed before any real image was measured: Overview 6-15 px from the outline, Detail 20-50 px."""
import numpy as np
PLATEAU = {"Overview": (6, 15), "Detail": (20, 50)}
def offset(prof, cnt, kind, npx=1024 * 1024):
    p = np.array(prof); n = np.array(cnt, float); x = np.arange(-60, 60) + .5; a, b = PLATEAU[kind]; i = (x > a) & (x < b); o = (-x > a) & (-x < b)
    if n[i].sum() < 500 or n[o].sum() < 500: return np.nan, np.nan, np.nan
    pi = (p[i] * n[i]).sum() / n[i].sum(); po = (p[o] * n[o]).sum() / n[o].sum(); con = pi - po
    if abs(con) < 10: return np.nan, np.nan, con
    q = (p - po) / con; c = [(k, x[k] + (.5 - q[k]) / (q[k + 1] - q[k])) for k in range(len(x) - 1) if q[k] < .5 <= q[k + 1] and abs(x[k]) < a + 10]
    if not c: return np.nan, np.nan, con
    s = min((v for _, v in c), key=abs); f = np.interp(s, np.arange(-60, 61), np.r_[0, np.cumsum(n)]) - np.cumsum(n)[59]; return s, 100 * f / npx, con
if __name__ == "__main__":
    import sys; sys.argv = ["x"]; from scipy import ndimage as ndi
    rng = np.random.default_rng(0)
    def edge(g, M, ok=True):
        d = np.where(M, ndi.distance_transform_edt(M) - .5, .5 - ndi.distance_transform_edt(~M)); b = np.floor(d).astype(int); k = (np.abs(d) < 60) & ok; i = b[k] + 60
        n = np.bincount(i, minlength=120); return np.bincount(i, g[k].astype(float), minlength=120) / np.maximum(n, 1), n
    for kind, sc in (("Overview", 12), ("Detail", 50)):
        f = ndi.gaussian_filter(rng.normal(size=(1024, 1024)), sc); T = f < np.quantile(f, .25)
        for blur in (1, 4):
            for noise in (10, 40):
                g = ndi.gaussian_filter(np.where(T, 60., 140.), blur) + rng.normal(0, noise, T.shape); out = []
                for w in (-3, 0, 2, 4):
                    M = T if w == 0 else ndi.distance_transform_edt(~T) <= w if w > 0 else ndi.distance_transform_edt(T) > -w; o, ar, _ = offset(*edge(g, M), kind); out.append(f"true {w:+d} px / {100*(M.mean()-T.mean()):+.2f} pp -> {o:+.2f} px / {ar:+.2f} pp")
                print(kind, "blur", blur, "noise", noise, "|", " | ".join(out))
