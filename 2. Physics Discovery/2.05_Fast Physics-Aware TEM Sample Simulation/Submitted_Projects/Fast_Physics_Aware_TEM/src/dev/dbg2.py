"""Development only: psi and incoherent intensity of crystals / grains against the reference, patch by patch, and the seam position."""
import sys, os, pickle, numpy as np
from pathlib import Path
from mlm3 import hrtem_desc as hd
import hkgen as G, hkphys as P
from tem_twin3.crystal import sigma_per_VA
from tem_twin3.multiscale.context import RenderContext
from tem_twin3.multiscale.wave import Window
from tem_twin3.multiscale import components as C
H = Path(os.environ["HK"], "data"); sig = sigma_per_VA(300) * 10
for fr in sys.argv[2:]:
    c0 = pickle.loads((H / "cache" / (fr + ".pkl")).read_bytes()); d = c0["desc"]; T = c0["truth"].astype(float); e = np.load(H / sys.argv[1] / (fr + ".npy")) - T
    tem = hd._tem_for(d); o = tem.optics(); L = P.Lens(o); n = L.window(256, hd.PX_NM, .04); sp = tem.specimen
    cry = next(c for c in sp.components if isinstance(c, (C.CrystalDomains, C.Polycrystal))); print("==", fr, "err", e.std())
    for ax in (0, 1):
        q = np.diff(e, axis=ax); q = q.T if ax else q; z = np.abs(q.reshape(q.shape[0], 32, 32).mean(2)) / (q.std() / 32 ** .5); s = np.median(z, 1); i = np.argsort(-s)[:3]; print("  axis", ax, "largest seams at line", i + 1, s[i].round(1), "step x1e5", [np.round(1e5 * np.median(np.abs(q[k].reshape(32, 32).mean(1))), 2) for k in i])
    zones = {}
    for i0, j0 in ((0, 0), (256, 256), (512, 256), (256, 768)):
        c = hd.patch_centre(d, i0, j0, 256); ctx = RenderContext(o, c, Window(0, 0, n, .04), hd.PX_NM, "atomic", (0., 0.), seed=sp.seed); r = cry.render(ctx)
        cg = G.geometry(sp, o, c, n, hd.PX_NM)
        if isinstance(cry, C.Polycrystal): w, inc = G.grain_wave(cry, cg, c, n, 300., L.lam, sig, hd.PX_NM)[:2]
        else: w, inc = G.crystal_wave(cry, cg, c, n, 300., L.lam, sig, hd.PX_NM, zones)
        ri = 0 * inc if r.inc is None else r.inc; s = slice(n // 2 - 280, n // 2 + 280); dI = (np.abs(w) ** 2 - np.abs(r.psi) ** 2)[s, s]; di = (inc - ri)[s, s]
        E = P.camera(L.image(w, .04, inc) - L.image(r.psi, .04, ri), .04, 256, hd.PX_NM)
        print("  patch", (i0, j0), "psi err %.1e" % np.abs(w - r.psi)[s, s].std(), "mean d|psi|2 %.1e" % dI.mean(), "mean dinc %.1e std %.1e" % (di.mean(), di.std()), "image err mean %.1e std %.1e edges %s" % (E.mean(), E.std(), np.array([E[0].mean(), E[-1].mean(), E[:, 0].mean(), E[:, -1].mean()]).round(6)), "saved image err mean %.1e" % e[i0:i0+256, j0:j0+256].mean(), flush=True)
