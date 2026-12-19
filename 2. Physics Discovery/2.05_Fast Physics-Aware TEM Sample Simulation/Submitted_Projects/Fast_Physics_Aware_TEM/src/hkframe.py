"""Whole frame in one window (second track: the reference computes the 660 000x frame in a single window, so its smooth
fields are interpolated over, and its amorphous texture repeats with, the period of that window)."""
import numpy as np
import hkgen as G
import hkphys as P
from mlm3 import hrtem_desc as hd


def description(sample, x_nm, y_nm, defocus_nm, n=1024, px_nm=hd.PX_NM, kv=300, cs_mm=1.2):
    """The field's description from the specimen's name and the stage position (no maps or images needed)."""
    return hd.frame_description(sample, x_nm, y_nm, n=n, px_nm=px_nm, defocus_nm=defocus_nm, kv=kv, cs_mm=cs_mm)


def exit_wave(desc, column=None):
    """(psi, incoherent intensity, lens, window points) on the window of the whole frame."""
    from tem_twin3.crystal import sigma_per_VA
    from tem_twin3.multiscale import components as C
    fr, kv = desc["frame"], float(desc["optics"]["kv"])
    n, px = fr["n"], fr["px_nm"]
    tem = hd._tem_for(desc)
    optics, sp = dict(tem.optics(), **(column or {})), tem.specimen
    G.TAU = tuple(1e-3 * v for v in optics.get("tau_mrad", (0.0, 0.0)))
    lens = P.Lens(optics)
    lam, sigma = lens.lam, sigma_per_VA(kv) * 10
    kind = {type(c): c for c in sp.components}
    parts, cry, poly, film = (kind.get(q) for q in (C.Particles, C.CrystalDomains, C.Polycrystal, C.AmorphousLayer))
    nw = lens.window(n, px, G.D)
    c = (fr["x_nm"], fr["y_nm"])
    G.TILE = 4.0
    while G.TILE < nw * G.D:
        G.TILE *= 2
    ctx = G.geometry(sp, optics, c, nw, px)
    fw = G.FilmWave(film.mat, film.t0, film.seed, film.cryst, kv, lam, sigma) if film is not None else None
    texture = lambda: G.texture_window(G.texture_tile(film.mat, film.t0, film.seed, film.cryst), c, nw)
    if cry is not None:
        sd, v = ctx.field(cry.thickness.parts, cry.thickness.edge_scale(), key="crystal")
        tmax = float(np.max(cry.thickness.combine(sd, v, G.D)))
        psi, inc = G.crystal_wave(cry, ctx, c, nw, kv, lam, sigma, px, {}, tmax + 2.0)
        if fw is not None:
            w = fw.wave(G.film_thickness(film, ctx), texture(), c, nw)
            psi, inc = psi * w, inc * np.abs(w) ** 2
        return psi, inc, lens, nw
    if poly is not None:
        psi, inc, t, dist = G.grain_wave(poly, ctx, c, nw, kv, lam, sigma, px)
        if poly.complexion:
            psi, inc = G.complexion_texture(poly, psi, inc, t, dist, c, nw, kv, lam, sigma)
        return psi, inc, lens, nw
    psi, inc = np.ones((nw, nw), np.complex64), None
    if fw is not None:
        psi = fw.wave(G.film_thickness(film, ctx), texture(), c, nw)
    if parts is None:
        return psi, inc, lens, nw
    pw = G.ParticleWaves(parts, kv, lam, sigma)
    h = nw * G.D / 2
    plist = parts.in_rect(c[0] - h, c[1] - h, c[0] + h, c[1] + h)
    att = np.abs(psi) ** 2
    if plist:
        bg = np.zeros((nw, nw), np.float32)
        G.add_particles(pw, psi, bg, c, nw, plist, px)
        bg *= att
        inc = bg if inc is None else inc + bg
    return psi, inc, lens, nw


def generate_frame(desc, column=None, quarter_turns=0):
    """The frame's image. column: aberrations of a real column (the twin's optics names); quarter_turns: rotation of the
    projector, in steps of 90 degrees."""
    psi, inc, lens, nw = exit_wave(desc, column)
    n = desc["frame"]["n"]
    out = P.camera(lens.image(psi, G.D, inc), G.D, n, desc["frame"]["px_nm"])
    G.TILE, G.TAU = 64.0, (0.0, 0.0)
    out = np.rot90(out, quarter_turns)
    return out + (3e-6 * np.random.default_rng(0).standard_normal(out.shape)).astype(np.float32)
