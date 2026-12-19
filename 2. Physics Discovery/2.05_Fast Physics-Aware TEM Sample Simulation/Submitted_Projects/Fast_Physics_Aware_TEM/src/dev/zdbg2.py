"""Development only: hkgen.ZoneAmplitudes against the reference zone table."""
import numpy as np, sys
import hkgen as G, hkphys as P
from tem_twin3.crystal import sigma_per_VA
from tem_twin3.multiscale import beams
from tem_twin3 import multiscale as ms
sig = sigma_per_VA(300) * 10
class Dom: pass
for mat, zone in (("SrTiO3", (0, 0, 1)), ("Si", (1, 1, 0)), ("Si", (0, 0, 1))):
    m = ms.material(mat); lut = beams.ZoneLUT(m, zone, kv=300, t_max_nm=120.0); ref = lut.node(4, -6)
    for km in (22.0, 26.0, 30.0):
        for kick in (True, False):
            G.ZONE_KMAX = km; d = Dom(); d.mat, d.zone = m, list(zone); z = G.ZoneAmplitudes(d, 300., sig, 120.0)
            b = z.node(4, -6)
            if not kick:
                i = np.eye(len(z.gz)); z.kick = (i, i); z.nodes = {}; b = z.node(4, -6)
            rg = lut.Gc @ z.E.T; dd = np.abs(rg[:, None, 0] - z.gz[None, :, 0]) + np.abs(rg[:, None, 1] - z.gz[None, :, 1]); j = dd.argmin(1); ok = dd.min(1) < 1e-3
            out = []
            for t in (20, 50, 100):
                k = int(t / z.L); r = ref[k - 1]; w = b[k][j] * ok; out.append("%d nm |dW| %.4f sum %.4f/%.4f" % (t, np.sqrt((np.abs(w - r)**2).sum()), (np.abs(w)**2).sum(), (np.abs(r)**2).sum()))
            tot = (np.abs(b[int(100 / z.L)][z.kp <= 14])**2).sum()
            print(mat, zone, "kmax", km, "kick", kick, "N", len(z.gz), "|", " | ".join(out), "| tot14 %.4f" % tot, flush=True)
