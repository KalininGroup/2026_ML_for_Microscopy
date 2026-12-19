"""Development only: compare the generator's crystal exit wave with the reference wave of one patch."""
import sys, os, pickle, numpy as np
from pathlib import Path
from mlm3 import hrtem_desc as hd
import hkgen as G, hkphys as P
from tem_twin3.crystal import sigma_per_VA
from tem_twin3.multiscale.context import RenderContext
from tem_twin3.multiscale.wave import Window
from tem_twin3.multiscale import components as C, beams
for fr in sys.argv[1:]:
    c0 = pickle.loads(Path(os.environ["HK"], "data/cache", fr + ".pkl").read_bytes()); d = c0["desc"]; px = hd.PX_NM
    tem = hd._tem_for(d); o = tem.optics(); L = P.Lens(o); n = L.window(256, px, .04); sp = tem.specimen
    cry = next(c for c in sp.components if isinstance(c, (C.CrystalDomains, C.Polycrystal)))
    print("==", fr, [type(c).__name__ for c in sp.components], "cls", np.bincount(d["maps"]["cls"].ravel(), minlength=8), "t %.1f..%.1f" % (d["maps"]["thickness_nm"].min(), d["maps"]["thickness_nm"].max()))
    for i0, j0 in ((0, 0), (512, 512)):
        cc = hd.patch_centre(d, i0, j0, 256)
        ctx = RenderContext(o, cc, Window(0, 0, n, .04), px, "atomic", (0., 0.), seed=sp.seed)
        r = cry.render(ctx)
        if isinstance(cry, C.CrystalDomains):
            w, inc = G.crystal_wave(cry, cc, n, 300., L.lam, sigma_per_VA(300) * 10, px, {}, lambda: r.psi)
            df = cry.domains[0].defects
            ds = [type(q).__name__ for dm in cry.domains if dm.defects is not None for q in dm.defects.near(cc[0]-17, cc[1]-17, cc[0]+17, cc[1]+17, margin=150.)]
            e = np.abs(w - r.psi); ri = np.zeros_like(inc) if r.inc is None else r.inc
            print(i0, "defects", ds, "tilt mrad %.1f %.1f" % tuple(1e3 * np.array(cry.bending.tilt(np.array([cc[0]]), np.array([cc[1]]))).ravel()) if cry.bending is not None else "",
                  "psi err rms %.3f (|psi-mean| %.3f) inc %.3f ref %.3f  err by quadrant" % (np.sqrt((e**2).mean()), r.psi.std(), inc.mean(), ri.mean()), np.sqrt([(q**2).mean() for q in (e[:n//2,:n//2], e[:n//2,n//2:], e[n//2:,:n//2], e[n//2:,n//2:])]).round(3))
            for k in np.unique(r.inst): print("   domain", k, "err %.3f" % np.sqrt((e[r.inst == k]**2).mean()), "best global phase %.2f" % np.angle(np.vdot(w[r.inst == k], r.psi[r.inst == k])))
            for nm, dm in [(x.name, x) for x in cry.domains]: print("   ", nm, "id", dm.domain, "origin", dm.origin)
            for lay in sp.components:
                if isinstance(lay, C.AmorphousLayer): q = lay.render(ctx); print("   layer", lay.mat.name, "t0", lay.t0, "mean psi", None if q.psi is None else q.psi.mean(), "std", None if q.psi is None else q.psi.std())
        else:
            ctm = RenderContext(o, cc, Window(0, 0, n, .04), px, "meso", (0., 0.), seed=sp.seed); m = cry.render(ctm)
            mw = G.MesoWave(d, L, i0 // 512, j0 // 512, n * .02); a, b = mw.load(d); w = mw.to(a, cc, n)
            e = np.abs(w - m.psi); e2 = np.abs(m.psi - r.psi)
            print(i0, "resample err %.4f max %.3f | lod err %.4f max %.3f | std %.3f  inc ref %.4f resampled err %.4f" % (np.sqrt((e**2).mean()), e.max(), np.sqrt((e2**2).mean()), e2.max(), r.psi.std(), 0 if r.inc is None else r.inc.mean(), 0 if r.inc is None else np.sqrt(((mw.to(b, cc, n) - r.inc)**2).mean())))
