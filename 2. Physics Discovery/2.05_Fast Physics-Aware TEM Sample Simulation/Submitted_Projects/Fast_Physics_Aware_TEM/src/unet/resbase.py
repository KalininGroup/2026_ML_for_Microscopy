"""Physics exit wave of a patch of a particle or film specimen (film texture from the mesoscale wave only, no seed): the
starting point that the residual network corrects. The same steps as hkgen.generate, for a patch anywhere in the frame."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlm3 import hrtem_desc as hd  # noqa: E402
import hkgen as G  # noqa: E402
import hkphys as P  # noqa: E402

PATCH, D = G.PATCH, G.D


class Field:
    def __init__(self, desc):
        from tem_twin3.multiscale import components as C
        from tem_twin3.crystal import sigma_per_VA
        fr, kv = desc["frame"], float(desc["optics"]["kv"])
        tem = hd._tem_for(desc)
        self.desc, self.px, self.sp, self.optics = desc, fr["px_nm"], tem.specimen, tem.optics()
        self.lens = P.Lens(self.optics)
        sigma = sigma_per_VA(kv) * 10
        kind = {type(c): c for c in self.sp.components}
        parts = kind.get(C.Particles)
        self.film = kind[C.AmorphousLayer]
        self.nw = self.lens.window(PATCH, self.px, D)
        self.fw = G.FilmWave(self.film.mat, self.film.t0, self.film.seed, self.film.cryst, kv, self.lens.lam, sigma)
        self.pw, self.parts, self.source = None, parts, desc
        if parts is not None:
            self.pw = G.ParticleWaves(parts, kv, self.lens.lam, sigma)
            self.source = G.without_particles(desc)

    def meso(self, ci, cj):
        """Texture and incoherent intensity of the film from a mesoscale window centred on camera pixel (ci, cj)."""
        s = G.MesoWave.quadrant(self.desc, self.lens, 0, 0).args[2]
        mw = G.MesoWave(self.desc, ci - s // 2, cj - s // 2, s)
        F, inc = mw.load(self.source)
        G.TEXTURE = "meso"
        dV = self.fw.split(F, mw.d0)[1]
        if G.FILM == "exact":
            self.fw.mu_lost = self.fw.sigma ** 2 * G.missing_band(self.film.mat, mw.tile_pixel())
        if inc is not None:
            inc = inc * np.maximum(np.abs(F), 0.6) ** (2 * (self.fw.mu / self.fw.mu0 - 1))
        return mw, dV, inc

    def wave(self, i0, j0, meso=None):
        """(psi, incoherent intensity) on the nw x nw grid of spacing D around the patch at camera pixel (i0, j0)."""
        mw, dV, inc0 = meso or self.meso(i0 + PATCH // 2, j0 + PATCH // 2)
        c, n = hd.patch_centre(self.desc, i0, j0, PATCH), self.nw
        ctx = G.geometry(self.sp, self.optics, c, n, self.px)
        psi = np.asarray(self.fw.wave(G.film_thickness(self.film, ctx), (mw.texture if G.FILM == "exact" else mw.to)(dV, c, n), c, n), np.complex64)
        inc = np.zeros((n, n), np.float32) if inc0 is None else mw.to(inc0, c, n).astype(np.float32)
        if self.parts is not None:
            h = n * D / 2
            bg, att = np.zeros((n, n), np.float32), np.abs(psi) ** 2
            G.add_particles(self.pw, psi, bg, c, n, self.parts.in_rect(c[0] - h, c[1] - h, c[0] + h, c[1] + h), self.px)
            inc = inc + bg * att
        return psi, inc
