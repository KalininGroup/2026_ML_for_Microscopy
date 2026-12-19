"""Development only: error of the one-period tables versus tilt, thickness and tilt split."""
import numpy as np, sys
import hkgen as G, hkphys as P
from tem_twin3.crystal import sigma_per_VA
from tem_twin3.multiscale import beams
from tem_twin3 import multiscale as ms
sig = sigma_per_VA(300) * 10
class Dom: pass
for mat, zone, ts in (("SrTiO3", (0, 0, 1), (20, 100)), ("Si", (1, 1, 0), (25, 50, 115)), ("Si", (0, 0, 1), (25, 50))):
    m = ms.material(mat); lut = beams.ZoneLUT(m, zone, kv=300, t_max_nm=120.0); key = mat + "_" + "".join(map(str, zone)); f0 = float(G.TABLES[key + "_f"])
    for ij in ((0, 0), (4, -6), (-14, 10)):
        ref = lut.node(*ij)
        for f in (f0,):
            G.TABLES[key + "_f"] = f; d = Dom(); d.mat, d.zone = m, list(zone); z = G.ZoneAmplitudes(d, 300., sig, 120.0); b = z.node(*ij)
            rg = lut.Gc @ z.E.T; dd = np.hypot(rg[:, None, 0] - z.gz[None, :, 0], rg[:, None, 1] - z.gz[None, :, 1]); j = dd.argmin(1); im = np.hypot(rg[:, 0], rg[:, 1]) < 5.72
            o = []
            for t in ts:
                k = int(t / z.L); w, r = b[k][j], ref[k - 1]; e = w - r; a = np.vdot(w[im], r[im]); ph = np.angle(a)
                o.append("%d nm all %.4f image %.4f (after phase %.3f rad: %.4f) worst %s" % (t, np.linalg.norm(e), np.linalg.norm(e[im]), ph, np.linalg.norm(w[im] * np.exp(1j * ph) - r[im]), [(tuple(rg[q, :2].round(1)), round(abs(e[q]), 4)) for q in np.argsort(-np.abs(e * im))[:2]]))
            print(key, ij, "f %.2f" % f, "unmatched", int((dd.min(1) > 1e-3).sum()), " | ".join(o), flush=True)
        G.TABLES[key + "_f"] = f0
