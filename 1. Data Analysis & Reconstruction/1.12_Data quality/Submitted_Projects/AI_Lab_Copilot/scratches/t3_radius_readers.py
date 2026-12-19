"""Track T: compare radius readers on true kernels (what the reader itself loses) and on the network's dense kernels."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.contracts import TipParams, render_tip
HY, HX = 40, 72
rms = lambda e: float(np.sqrt(np.mean(e ** 2)))

def curvature(K, px, reach):
    """least squares depth = r^2/2R over pixels within `reach` nm (at least the 8 neighbours)"""
    v, u = np.mgrid[-HY:HY+1, -HX:HX+1]
    out = np.empty(len(K))
    for i in range(len(K)):
        r2 = (u*u + v*v) * px[i]**2
        m = (r2 > 0) & ((r2 <= reach**2) | (np.maximum(abs(u), abs(v)) <= 1))
        d = -K[i][m]; q = r2[m]
        out[i] = np.clip((q*q).sum() / max(2*(q*d).sum(), 1e-9), .5, 60)
    return out

def bank(p):
    c = [(R, 0.) for R in np.arange(2, 60.5, 1)] + [(2., a) for a in np.arange(3, 60.5, 1)]
    return np.array([max(a) for a in c]), np.stack([-render_tip(TipParams(R, 15., a), p, (HY, HX)) for R, a in c]).astype(np.float32)

def fit(K, px, depth):
    """effective radius of the best cap or plateau tip, mean |diff| clipped at `depth` nm, over the union"""
    out = np.empty(len(K))
    for p in np.unique(px):
        r, B = bank(p)
        for i in np.flatnonzero(px == p):
            h = depth[i]; a = np.minimum(-K[i], h); b = np.minimum(B, h)
            n = np.maximum(((a < h) | (b < h)).sum((1, 2)), 1)
            out[i] = r[(np.abs(a - b).sum((1, 2)) / n).argmin()]
    return out

if __name__ == "__main__":
    for name in ("tune", "tune_sparse"):
        z = np.load(Path(sys.argv[1]) / f"{name}.npz")
        t, px, cls, rel = z["radius"], z["pixel"], z["cls"], z["relief"]
        groups = {"all": t > 0, "blunt": cls == 1, "fract": cls == 2, "1nm": px == 1, "5nm": px == 5}
        print(f"\n{name}: n {len(t)}, px {np.unique(px, return_counts=True)}, truth mean {t.mean():.1f} median {np.median(t):.1f} sd {t.std():.1f}, relief quartiles {np.percentile(rel, [25,50,75]).round(1)}")
        def row(label, p):
            print(f"  {label:34s}" + " ".join(f"{g} {rms((p-t)[m]):6.2f}" for g, m in groups.items()) + f"  bias {np.mean(p-t):6.2f}")
        row("constant 18", np.full(len(t), 18.)); row("best constant (truth mean)", np.full(len(t), t.mean()))
        row("apex head (current)", np.maximum(z["main"][:, 0], z["main"][:, 2]))
        for src in ("true_kernel", "kernel"):
            K = z[src]
            for reach in (3, 6, 10): row(f"{src} curvature {reach} nm", curvature(K, px, reach))
            for label, d in (("5 nm", np.full(len(t), 5.)), ("15 nm", np.full(len(t), 15.)), ("window p-p", np.clip(z["ptp"], 1, 60))):
                row(f"{src} fit depth {label}", fit(K, px, d))
