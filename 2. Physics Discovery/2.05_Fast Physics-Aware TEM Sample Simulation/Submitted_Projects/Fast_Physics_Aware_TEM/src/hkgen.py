"""Challenge 2.5, main task: generate(description) -> 1024 x 1024 atomic-resolution image.

What it uses of the twin: hd.patch_input (the mesoscale exit wave; for particle specimens also of the same field
without its particles) and the specimen geometry that follows from description["spec"] (ms.build: particle list,
crystal orientations, thickness, bending, defect displacement fields). No multislice and no atomic-level rendering.

  films          mesoscale wave, corrected for its coarser sampling and its wider collection angle
  particles      film wave x many-beam (scattering matrix) exit wave of every particle over its chord thickness
  polycrystals   mesoscale wave on a finer grid
  single crystals  many-beam amplitudes W_g(thickness, tilt), synthesised with the lattice displacement of defects
"""
import contextlib
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
import numpy as np
import scipy.fft as sf
from scipy.linalg import solveh_banded
from mlm3 import hrtem_desc as hd
import hkphys as P

D = 0.04                           # nm, grid of the exit wave
KPASS = (2 / 3) / (2 * D)          # 1/nm
BG = 0.7                           # fraction of the electrons scattered beyond the kept beams that forms a background
PATCH = 256
CRYSTAL_GRID = 4                   # points between the nodes of a crystal's amplitude maps
ZONE_KMAX = 26.0                   # beams of the zone-axis tables (1/nm)
TABLES = {}                        # effective Hamiltonians of the zone-axis crystals (hk_tables.npz)
DITHER = 3e-6                      # white noise (rms, vacuum = 1): rounding-level offsets between patches would count as seams
DITHER_CRYSTAL = 3e-4              # crystals: in units of the contrast (rms) of the frame; their error is a regular fringe of 1e-5 of the contrast
BEAMS = "reach"                    # beams of a crystal: "reach" (chosen like the reference) or "frame" (only up to the thickness of the frame, as before)
TEXTURE = "meso"                   # amorphous texture: "meso" (from the mesoscale wave) or "procedural" (from the specimen seed)
TILE = 64.0                        # nm, period of the amorphous texture: 64 for 256 px patches, 128 for a whole 1024 px window
NANOTUBES = "atoms"                # nanotubes shorter than 240 nm: "atoms" or "crystal" (wrong, as before)
PARTICLES = "column"               # "column": every pixel on its own; "propagate": beams combined in the middle of the particle, then carried to its exit plane
BEAM_SUM = None                    # the sum over the beams of a particle on a GPU (unet/resgen.py)
TAU = (0.0, 0.0)                   # beam tilt (rad) of a misaligned microscope
FILM = "old"                       # texture from the mesoscale wave: "old" (mean correction of its sampling) or "exact" (sampling undone, missing band as absorption)
_f = Path(__file__).resolve().parent / "hk_film.npz"
SPECTRA = dict(np.load(_f)) if _f.is_file() else {}    # film/spectra.py: potential spectrum of every amorphous material
MU_TEXTURE = {}                    # extra absorption (1/nm) per film material: scattering of the texture beyond the meso grid


# ------------------------------------------------------------------------------------------------ helpers
def tables():
    """hk_tables.npz, too large for the repository: made by make_tables.py at the first crystal (about 15 s, once)."""
    f = Path(__file__).resolve().parent / "hk_tables.npz"
    if TABLES:
        return TABLES
    if f.with_name("hk_tables_ad.npz").is_file():                           # better: tilt dependence by automatic differentiation (crystal/make_tables_ad.py)
        f = f.with_name("hk_tables_ad.npz")
    if not f.is_file():
        lock = f.with_suffix(".lock")
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            mine = True
        except FileExistsError:                                             # another process is making them
            mine, t0 = False, time.time()
            while not f.is_file() and lock.exists() and time.time() - t0 < 300:
                time.sleep(1)
        except OSError:                                                     # read-only folder: keep them in the temporary folder
            mine, f = False, Path(tempfile.gettempdir()) / "hk_tables.npz"
        if not f.is_file():
            print("hkgen: making %s (once)" % f, file=sys.stderr, flush=True)
            tmp = f.with_name("hk_tables_%d.npz" % os.getpid())
            r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "make_tables.py"), str(tmp)], capture_output=True, text=True,
                               env=dict(os.environ, PYTHONPATH=os.pathsep.join(q for q in sys.path if q)))
            if r.returncode == 0:
                os.replace(tmp, f)
            else:
                tmp.unlink(missing_ok=True)
                print("hkgen: WARNING, make_tables.py failed, the single crystals will score much lower:\n" + r.stderr[-1500:], file=sys.stderr, flush=True)
        if mine:
            lock.unlink(missing_ok=True)
    if f.is_file():
        TABLES.update(np.load(f))
    return TABLES


_CRY = {}


def crystal_model(mat, kv, sigma):
    key = (mat.name, kv)
    if key not in _CRY:
        _CRY[key] = P.CrystalModel(mat.structure, kv, sigma)
    return _CRY[key]


def geometry(sp, optics, c, n, px):
    """The twin's helper for smooth specimen fields (thickness, bending) on the window of one patch: no rendering."""
    from tem_twin3.multiscale.context import RenderContext
    from tem_twin3.multiscale.wave import Window
    return RenderContext(optics, c, Window(0.0, 0.0, n, D), px, "meso", (0.0, 0.0), seed=sp.seed)


def film_thickness(film, ctx):
    if film.geom is not None:
        sd, sm = ctx.field(film.geom.parts, film.geom.edge_scale(), key="film")
        return np.asarray(film.geom.combine(sd, sm, D), np.float32)
    return np.asarray(ctx.field(lambda X, Y: film.thickness_fn(X, Y, D), film.scale, key="film", feature_nm=film.feature), np.float32)


def without_particles(desc, pops=None):
    """The same field without its particles (or without the populations pops)."""
    spec = hd._spec(desc["spec"])
    if spec["type"] == "powder":
        spec["number_per_um2"] = 0.0
    else:
        for k, p in enumerate(spec["particles"]):
            if pops is None or k in pops:
                p["number_per_um2"] = 0.0
                p.pop("density_per_um2", None)
    return dict(desc, spec=spec)


@contextlib.contextmanager
def no_image():
    """hd.patch_input also images the mesoscale wave (40 % of its time); only the wave is needed here, so the lens is skipped."""
    from tem_twin3.multiscale import engine
    f = getattr(engine, "ctf_image_tilted", None)
    if f is None:                                                           # another version of the twin: do without this shortcut
        yield
        return
    engine.ctf_image_tilted = lambda psi, win, optics, inc=None, zgrad=(0.0, 0.0), max_levels=32: np.zeros(psi.shape, np.float32)
    try:
        yield
    finally:
        engine.ctf_image_tilted = f


class MesoWave:
    """The mesoscale exit wave around a square of the frame, resampled to the windows of its patches."""

    def __init__(self, desc, i0, j0, s):
        self.args = (i0, j0, s)
        self.c = hd.patch_centre(desc, i0, j0, s)

    @classmethod
    def quadrant(cls, desc, lens, qi, qj):
        px = desc["frame"]["px_nm"]
        d0 = px / 1.5
        # the twin's amorphous texture repeats with a period that doubles when the window exceeds 64 nm: stay below it
        s = int((1079 * d0 - 2 * lens.deloc(min(0.5 / px, lens.info_limit()))) / (1.3 * px))
        s -= s % 2
        return cls(desc, qi * 2 * PATCH + PATCH - s // 2, qj * 2 * PATCH + PATCH - s // 2, s)

    def load(self, desc):
        with no_image():
            w = hd.patch_input(desc, *self.args)["wave"]
        self.n0, self.d0 = w["window_n"], w["window_px_nm"]
        return w["psi"][::-1].copy(), None if w["incoherent"] is None else w["incoherent"][::-1].copy()

    def to(self, a, c, n):
        if a is None:
            return None
        x0 = -(self.n0 - 1) / 2 * self.d0
        x = (np.arange(n) - (n - 1) / 2) * D
        Ax = P.sinc_matrix(x + c[0] - self.c[0], x0, self.d0, self.n0)
        Ay = P.sinc_matrix(x + c[1] - self.c[1], x0, self.d0, self.n0)
        return (Ay @ a.real) @ Ax.T + (1j * ((Ay @ a.imag) @ Ax.T) if np.iscomplexobj(a) else 0)

    def tile_pixel(self):
        """Spacing of the periodic texture tile from which the twin interpolates this window."""
        L = 4.0
        while L < self.n0 * self.d0:
            L *= 2
        return L / P.good_size(L / self.d0)

    def texture(self, a, c, n):
        """Texture on the window of a patch. The twin reads it bilinearly from a slightly finer tile, a blur that varies over
        the window; the sampling positions are known, so the values of the tile follow from a linear system per axis."""
        dt = self.tile_pixel()
        if getattr(self, "_from", None) is not a:
            src, x0 = a, [0.0, 0.0]
            for q in (1, 0):                                                # y (rows), then x: least squares, tridiagonal
                a = a if q else a.T
                f = (self.c[q] + (np.arange(self.n0) - (self.n0 - 1) / 2) * self.d0) / dt
                i = np.floor(f).astype(int)
                w, i, x0[q] = f - i, i - i[0], i[0] * dt
                m = i[-1] + 2
                diag, off, rhs = np.full(m, 1e-5), np.zeros(m), np.zeros((m, a.shape[1]))
                np.add.at(diag, i, (1 - w) ** 2)
                np.add.at(diag, i + 1, w ** 2)
                np.add.at(off, i + 1, w * (1 - w))                          # off[j]: element (j - 1, j)
                np.add.at(rhs, i, (1 - w)[:, None] * a)
                np.add.at(rhs, i + 1, w[:, None] * a)
                a = solveh_banded(np.stack([off, diag]), rhs, check_finite=False)
            self._tile, self._x0, self._from = a.T.astype(np.float32), x0, src
        x = (np.arange(n) - (n - 1) / 2) * D
        Ax, Ay = (P.sinc_matrix(c[k] + x, self._x0[k], dt, self._tile.shape[1 - k]) for k in (0, 1))
        return ((Ay @ self._tile) @ Ax.T).astype(np.float32)


def missing_band(mat, dt):
    """Variance per nm of film (V^2 nm) of the texture between the limits of the mesoscale tile and of the fine grid."""
    k = (np.arange(400) + 0.5) / 400 * 0.5 / D
    kx, ky = k[None, :], k[:, None]
    S = np.interp(np.hypot(kx, ky), *SPECTRA[mat.name], right=0.0) * (np.maximum(kx, ky) > 0.5 / dt)
    return 4 * float(S.sum()) * (k[1] - k[0]) ** 2


_TILE = {}


def texture_tile(mat, t0, seed, cryst=None):
    """Projected-potential fluctuation (V nm, for thickness t0) of the specimen's periodic amorphous texture, 64 nm."""
    from tem_twin3.multiscale import wave as W, structures as S
    key = (mat.name, round(t0, 3), seed, TILE)
    if key not in _TILE:
        n = int(round(TILE / D))
        if mat.n_total * TILE * TILE * t0 <= 2e6:
            win = W.Window((n - 1) / 2 * D, (n - 1) / 2 * D, n, D)
            V = W.projected_potential(S.amorphous_tile(mat, TILE, t0, seed=seed, crystallites=cryst), win)
        else:
            V = W.gaussian_potential(mat, n, D, t0, seed=seed, L=TILE)
        while len(_TILE) > 3:
            _TILE.pop(next(iter(_TILE)))
        _TILE[key] = (V - V.mean()).astype(np.float32)
    return _TILE[key]


def texture_window(T, c, n):
    """The periodic texture on the window of n points centred at c (whole-pixel roll and Fourier sub-pixel shift)."""
    s = [(v - (n - 1) / 2 * D) / D for v in c]
    i = [int(math.floor(v)) for v in s]
    m = T.shape[0]
    A = np.roll(T, (-i[1], -i[0]), (0, 1))
    k = np.fft.fftfreq(m)
    A = sf.ifft2(sf.fft2(A) * np.exp(2j * math.pi * (k[None, :] * (s[0] - i[0]) + k[:, None] * (s[1] - i[1])))).real
    return A[:n, :n].astype(np.float32)


class FilmWave:
    """Amorphous film at the atomic level from its mesoscale wave: thickness from |psi|, texture from the phase."""

    def __init__(self, mat, t0, seed, cryst, kv, lam, sigma):
        self.mat, self.t0, self.seed, self.cryst, self.sigma = mat, t0, seed, cryst, sigma
        self.mu0 = mat.mu_per_nm(kv, 120.0)
        self.mu = mat.mu_per_nm(kv, min(120.0, lam * 0.5 / D * 1e3))

    def split(self, psi, d0):
        a = np.abs(psi)
        self.solid = a < 0.6                                                # grid bars
        t = np.clip(-2 * np.log(np.maximum(a, 0.6)) / self.mu0, 0, None)
        if TEXTURE == "procedural":
            return t.astype(np.float32), None
        ph = np.angle(psi * np.exp(-1j * self.sigma * self.mat.V0 * t))
        dV = np.where(t > 0.5, ph / (self.sigma * np.sqrt(np.maximum(t, 0.5) / self.t0)), 0)
        if FILM == "exact":
            return t.astype(np.float32), dV.astype(np.float32)
        dt = 64.0 / P.good_size(64.0 / d0)                                  # its tile was sampled bilinearly: undo that
        g = 1 / np.sinc(np.fft.fftfreq(psi.shape[0], d0) * dt) ** 2
        dV = sf.ifft2(sf.fft2(dV) * (g[None, :] * g[:, None])).real
        return t.astype(np.float32), dV.astype(np.float32)

    mu_lost = 0.0                                                           # 1/nm: scattering by the texture that the mesoscale grid cannot hold

    def wave(self, t, dV, c, n):
        mu = self.mu
        if dV is None:
            dV = texture_window(texture_tile(self.mat, self.t0, self.seed, self.cryst), c, n)
        else:
            mu = mu + MU_TEXTURE.get(self.mat.name, 0.0) + self.mu_lost
        t = np.clip(t, 0, None)
        return np.exp(1j * self.sigma * (self.mat.V0 * t + np.sqrt(t / self.t0) * dV) - 0.5 * mu * t).astype(np.complex64)


# ------------------------------------------------------------------------------------------------ particles
class ParticleWaves:
    def __init__(self, comp, kv, lam, sigma):
        self.comp, self.kv, self.lam, self.sigma = comp, kv, lam, sigma
        self.tab, self.lock = {}, threading.RLock()

    def atomic(self, p):
        """Particles the reference builds from atoms (the very long ones stay mesoscale)."""
        if p.pop.shape == "nanotube":
            return p.extent / D < 6000
        return p.pop.volume(p.size) * p.pop.mat.n_total < 4e6 and p.extent / D < 6000

    def bodies(self, p):
        for role, body, minus in self.comp._bodies(p):
            mat = p.pop.shell_mat if role == "shell" else p.pop.mat
            Rc = p.R @ p.pop.R_sc if (role != "shell" or getattr(p.pop, "epitaxial", True)) else p.R
            yield role, mat, Rc, body.rotated(p.R), None if minus is None else minus.rotated(p.R)

    def table(self, p, role, mat, Rc, tmax):
        key = (p.id, role)
        with self.lock:
            if key not in self.tab:
                dt = 0.25
                self.tab[key] = (dt,) + crystal_model(mat, self.kv, self.sigma).smatrix_table(
                    Rc, dt, int(math.ceil(tmax / dt)) + 1, k_pass=KPASS, tilt=TAU)
            return self.tab[key]

    def wave(self, p, x, y):
        """Exit wave of particle p on the grid x, y (nm, from its centre)."""
        if p.pop.shape == "nanotube" and NANOTUBES == "atoms":
            return self.nanotube(p, x, y)
        X, Y = np.meshgrid(x, y)
        psi = np.ones(X.shape, np.complex64)
        bs = list(self.bodies(p))
        r = 0.5 * p.extent + 0.1
        g = np.linspace(-r, r, 161)
        GX, GY = np.meshgrid(g, g)
        zt = -min(float(np.min(np.where(b.thickness(GX, GY) > 0, b.chord(GX, GY)[0], np.inf))) for _, _, _, b, _ in bs)
        zt = -zt + 0.3 * math.ceil((zt + max(float(np.max(np.where(b.thickness(GX, GY) > 0, b.chord(GX, GY)[1], -np.inf))) for _, _, _, b, _ in bs)) / 0.3) + 0.15
        if len(bs) == 2:                                                    # two crystals in a row: propagating the product loses the phase between their beams
            return self.core_shell(p, bs, x, y, X, Y, zt, GX, GY)
        ze, zt = zt, zt if PARTICLES == "column" else 0.0
        for role, mat, Rc, b, minus in bs:
            z0, z1 = b.chord(X, Y)
            z0, z1 = np.where(z1 > z0, z0, 0.0), np.where(z1 > z0, z1, 0.0)
            tab = self.table(p, role, mat, Rc, float(np.max(b.thickness(GX, GY))) + 0.3)
            self.pass_through(psi, tab, x, y, z0, z1, zt)
        return self.to_exit(psi, ze - zt)

    def nanotube(self, p, x, y):
        """Short nanotube: rolled sheets of atoms, so thin that one phase grating in the middle of the tube is enough."""
        from tem_twin3.multiscale import structures as S, wave as W
        at = S.carbon_nanotube(p.size["L"], p.size["d"], p.size.get("walls", 1), seed=p.id, element=p.pop.cnt_element).transformed(p.R)
        z0, z1 = float(at.pos[:, 2].min()), float(at.pos[:, 2].max())
        n = P.good_size(max(len(x), len(y)) + 50)
        win = W.Window(float(x[0]) + (n - 1) / 2 * D, float(y[0]) + (n - 1) / 2 * D, n, D)
        q = at.pos[:, :2] - (x[0], y[0])
        V = W.projected_potential(at.select(np.all((q > -0.5) & (q < (n - 12) * D), axis=1)), win)
        k = np.fft.fftfreq(n, D)
        w = np.exp((1j - P.ABSORB) * self.sigma * V)
        w = sf.ifft2(sf.fft2(w - 1) * (k[None] ** 2 + k[:, None] ** 2 < KPASS ** 2)) + 1
        return self.to_exit(w.astype(np.complex64), z0 + 0.3 * math.ceil((z1 - z0) / 0.3))[:len(y), :len(x)]

    def to_exit(self, psi, dz):
        """Free propagation over dz (nm): the diffracted beams leave sideways (by lambda g dz) and the edges blur."""
        if dz == 0:
            return psi
        m = [P.good_size(n + 60) for n in psi.shape]
        ky, kx = (np.fft.fftfreq(n, D) for n in m)
        H = np.exp(-1j * math.pi * self.lam * dz * (kx[None] ** 2 + ky[:, None] ** 2) + 2j * math.pi * dz * (kx[None] * TAU[0] + ky[:, None] * TAU[1]))
        a = sf.ifft2(sf.fft2(psi - 1, m) * H.astype(np.complex64))          # vacuum stays 1
        return (a[:psi.shape[0], :psi.shape[1]] + 1).astype(np.complex64)

    def beams(self, tab):
        dt, gb, b = tab
        kp = np.hypot(gb[:, 0], gb[:, 1])
        return np.nonzero((kp < KPASS) & ((np.abs(b).max(0) > 2e-3) | (kp < 1e-9)))[0]

    def pass_through(self, psi, tab, x, y, z0, z1, zt, h=None, ah=None, out=None):
        """Multiply psi by the exit wave of a body between z0 and z1, carried on to the plane zt. With h, ah: the same for
        an incident beam h of amplitude ah (per pixel), added to out."""
        dt, gb, b = tab
        m = z1 - z0 > 1e-3
        if not m.any():
            return
        t = (z1 - z0)[m]
        k = np.minimum(t / dt, len(b) - 1.001)
        k0 = k.astype(np.int32)
        f = (k - k0).astype(np.float32)
        ze = z1[m]
        ii, jj = np.nonzero(m)
        acc = np.zeros(len(k), np.complex64)
        h = np.zeros(2) if h is None else h
        if BEAM_SUM is not None:
            acc = BEAM_SUM(b, gb, self.beams(tab), k0, f, ze, t, h, zt, self.lam, TAU, x, y, ii, jj)
        for q in self.beams(tab) if BEAM_SUM is None else ():
            g = gb[q, :2] + h
            ph = 2 * math.pi * gb[q, 2] * ze - math.pi * self.lam * ((g @ g) * (zt - ze) + (h @ h) * t) + 2 * math.pi * (g[0] * TAU[0] + g[1] * TAU[1]) * (zt - ze)
            acc += (b[k0, q] * (1 - f) + b[k0 + 1, q] * f) * np.exp(1j * ph).astype(np.complex64) \
                * np.exp(2j * math.pi * g[0] * x).astype(np.complex64)[jj] * np.exp(2j * math.pi * g[1] * y).astype(np.complex64)[ii]
        if out is None:
            psi[m] *= acc
        else:
            out[m] += acc * ah[m]

    def core_shell(self, p, bs, x, y, X, Y, zt, GX, GY):
        core, shell = (next(q for q in bs if q[0] == r) for r in ("core", "shell"))
        z0, z1 = shell[3].chord(X, Y)
        z0, z1 = np.where(z1 > z0, z0, 0.0), np.where(z1 > z0, z1, 0.0)
        a0, a1 = core[3].chord(X, Y)
        hit = a1 > a0
        a0, a1 = np.where(hit, a0, 0.0), np.where(hit, a1, 0.0)
        ts = self.table(p, "shell", shell[1], shell[2], float(np.max(shell[3].thickness(GX, GY))) + 0.3)
        tmax = float(np.max(core[3].thickness(GX, GY))) + 0.3
        psi = np.ones(X.shape, np.complex64)
        self.pass_through(psi, ts, x, y, np.where(hit, 0, z0), np.where(hit, 0, z1), zt)      # beside the core
        if not hit.any():
            return psi
        dt, gb, b = ts
        ttop = np.where(hit, a0 - z0, 0.0)
        n1 = int(math.ceil(ttop.max() / dt)) + 1
        amp = np.abs(b[:n1 + 1]).max(0)
        sel = [q for q in self.beams(ts) if amp[q] > 0.015]
        sel = sorted(sel, key=lambda q: -amp[q])[:24]
        k = np.minimum(ttop / dt, len(b) - 1.001)
        k0 = k.astype(np.int32)
        f = k - k0
        out = np.zeros(X.shape, np.complex64)
        for q in sel:
            ah = (b[k0, q] * (1 - f) + b[k0 + 1, q] * f) * np.exp(2j * math.pi * gb[q, 2] * a0)
            key = (p.id, "core", int(q))
            if key not in self.tab:
                nt = int(math.ceil(tmax / 0.25)) + 1
                self.tab[key] = (0.25,) + crystal_model(core[1], self.kv, self.sigma).smatrix_table(
                    core[2], 0.25, nt, tilt=(TAU[0] - self.lam * gb[q, 0], TAU[1] - self.lam * gb[q, 1]), k_pass=KPASS)
            self.pass_through(None, self.tab[key], x, y, a0, a1, zt, gb[q, :2], ah, out)
        psi[hit] = out[hit]
        self.pass_through(psi, ts, x, y, np.where(hit, a1, 0), np.where(hit, z1, 0), zt)      # exit-side shell
        return psi


    def mesoscale(self, p, x, y, px):
        """Wave and incoherent intensity of a particle too large for an atomic model: independent two-beam solutions for its
        chord thickness (the mesoscale model), tabulated over the thickness."""
        from tem_twin3.multiscale.beams import reflection_set
        X, Y = np.meshgrid(x, y)
        psi, inc = np.ones(X.shape, np.complex64), np.zeros(X.shape, np.float32)
        tau = (1e3 * TAU[0], 1e3 * TAU[1])
        for role, mat, Rc, b, minus in self.bodies(p):
            t = b.thickness(X, Y) - (0 if minus is None else minus.thickness(X, Y))
            m = t > 1e-3
            if not m.any():
                continue
            rs = reflection_set(mat, self.kv)
            Gb = rs.beam_frame(Rc)
            idx = rs.active(Gb, tau, t_max=float(t[m].max()))
            mu0 = 0.35 * mat.mu_per_nm(self.kv, 120.0)
            tm = t[m]
            w = np.ones(len(tm), np.complex64)
            if len(idx):
                dt = 0.004
                ts = np.arange(int(tm.max() / dt) + 3) * dt
                s0 = rs.excitation(Gb, tau)[idx]
                p0, pg = rs.amplitudes(idx, np.repeat(s0[None, :], len(ts), 0), ts)
                k = tm / dt
                k0 = k.astype(np.int32)
                f = (k - k0).astype(np.float32)
                at = lambda a: a[k0] * (1 - f) + a[k0 + 1] * f
                gp = Gb[idx, :2]
                res = np.hypot(gp[:, 0], gp[:, 1]) < min(0.45 / D, 0.5 / px)
                ii, jj = np.nonzero(m)
                w = at(p0.astype(np.complex64))
                for q in np.nonzero(res)[0]:
                    w = w + at(pg[:, q].astype(np.complex64)) * np.exp(2j * math.pi * gp[q, 0] * x).astype(np.complex64)[jj] \
                        * np.exp(2j * math.pi * gp[q, 1] * y).astype(np.complex64)[ii]
                if (~res).any():
                    inc[m] += (at(np.sum(np.abs(pg[:, ~res]) ** 2, 1)) * np.exp(-mu0 * tm)).astype(np.float32)
            psi[m] *= (w * np.exp(1j * self.sigma * mat.V0 * tm - 0.5 * mu0 * tm)).astype(np.complex64)
        return psi, inc


def add_particles(pw, psi, bg, c, n, parts, px=hd.PX_NM):
    x = (np.arange(n) - (n - 1) / 2) * D
    for p in parts:
        bx, by = p.x - c[0], p.y - c[1]
        r = 0.5 * p.extent + 1.5
        j0, j1 = np.searchsorted(x, [bx - r, bx + r])
        i0, i1 = np.searchsorted(x, [by - r, by + r])
        if j1 <= j0 or i1 <= i0:
            continue
        if not pw.atomic(p):
            w, i_ = pw.mesoscale(p, x[j0:j1] - bx, x[i0:i1] - by, px)
            psi[i0:i1, j0:j1] *= w
            bg[i0:i1, j0:j1] += i_
            continue
        w = pw.wave(p, x[j0:j1] - bx, x[i0:i1] - by)
        psi[i0:i1, j0:j1] *= w
        loss = np.clip(1 - np.abs(w) ** 2, 0, 1)
        bg[i0:i1, j0:j1] += BG * np.clip(P.ndi.gaussian_filter(loss, 0.4 / D, mode="nearest"), 0, 1)


# ------------------------------------------------------------------------------------------------ single crystals
class ZoneAmplitudes:
    """W_g(t, tilt) of a crystal near a zone axis: scattering-matrix tables on a 0.5 mrad grid of tilts."""
    STEP = 0.5

    def __init__(self, dom, kv, sigma, tmax):
        st = dom.mat.structure
        self.zone, self.mat = dom.zone, dom.mat.name
        self.cm = crystal_model(dom.mat, kv, sigma)
        e1, e2, z = st.zone_frame(dom.zone)
        self.E = np.array([e1, e2, z])                                      # crystal Cartesian -> zone frame
        self.L = float(np.linalg.norm(np.asarray(dom.zone, float) @ st.A)) / 10
        self.nt = int(math.ceil(max(tmax, self.reach(tmax - 7)) / self.L)) + 1     # tmax: 12 nm above the thickest point of the frame
        self.nodes = {}

    @staticmethod
    def reach(t):
        """Thickness up to which the reference looks for noticeable beams when its window is at most t nm thick."""
        return next((v for v in (60.0, 120.0, 250.0) if v >= t + 5), 500.0)

    def node(self, i, j):
        if (i, j) not in self.nodes:
            cm = self.cm
            key = self.mat + "_" + "".join(str(v) for v in self.zone)
            th = np.array([i, j]) * self.STEP * 1e-3
            if key + "_T00" in tables():                                     # one-period scattering matrix, Taylor series in the tilt (mrad)
                self.gz = TABLES[key + "_g"]
                self.kp = np.hypot(self.gz[:, 0], self.gz[:, 1])
                a, f = 2j * math.pi * self.L * (self.gz[:, :2] @ th), float(TABLES[key + "_f"])
                U, (u, v) = TABLES[key + "_T00"].copy(), np.array([i, j]) * self.STEP
                for p in range(4):
                    for q in range(4 - p):
                        T, w = TABLES.get("%s_T%d%d" % (key, p, q)), u ** p * v ** q
                        if p + q == 0 or T is None or w == 0:
                            continue
                        if T.dtype == np.float16:
                            w = np.float32(w * float(TABLES["%s_S%d%d" % (key, p, q)]))
                            U.real += w * T[0].astype(np.float32)
                            U.imag += w * T[1].astype(np.float32)
                        else:
                            U += np.float32(w) * T
                U = (np.exp((1 - f) * a)[:, None] * U * np.exp(f * a)[None, :]).astype(np.complex64)
                K0, v0 = None, np.eye(1, len(a), dtype=np.complex64)[0]
            elif key + "_U" in TABLES:                                       # one-period scattering matrix (make_tables.py)
                self.gz = TABLES[key + "_g"]
                self.kp = np.hypot(self.gz[:, 0], self.gz[:, 1])
                a, f = 2j * math.pi * self.L * (self.gz[:, :2] @ th), float(TABLES[key + "_f"])
                U = TABLES[key + "_U"]
                if i or j:
                    U = U + np.float32(th[0]) * TABLES[key + "_Ux"] + np.float32(th[1]) * TABLES[key + "_Uy"]
                    if key + "_Uxx" in TABLES:
                        U = U + np.float32(th[0] ** 2) * TABLES[key + "_Uxx"] + np.float32(th[1] ** 2) * TABLES[key + "_Uyy"] \
                            + np.float32(th[0] * th[1]) * TABLES[key + "_Uxy"]
                U = np.exp((1 - f) * a)[:, None] * U * np.exp(f * a)[None, :]
                U = U.astype(np.complex64)
                K0, v0 = None, np.eye(1, len(a), dtype=np.complex64)[0]
            else:
                if not hasattr(self, "M0"):
                    _, self.gz, self.kp, V = cm.zone_beams(self.E, ZONE_KMAX)
                    self.M0 = cm.sigma * (1 + 1j * P.ABSORB) * V
                    self.kick = self._kick(cm)
                s = -0.5 * cm.lam * self.kp ** 2 + self.gz[:, :2] @ th
                U = P.expm(1j * (self.M0 + np.diag(2 * math.pi * s)) * self.L)
                K0, v0 = self.kick[0], self.kick[1][:, 0]
            v = np.zeros((self.nt + 1, len(v0)), np.complex128 if K0 is not None else np.complex64)
            v[0] = v0
            for k in range(self.nt):
                v[k + 1] = U @ v[k]
            if K0 is not None:
                v = v @ K0.T
                v[0] = 0
                v[0, 0] = 1
            self.nodes[(i, j)] = v.astype(np.complex64)
        return self.nodes[(i, j)]

    def kept(self, t):
        """Beams with noticeable amplitude near the zone axis, within 14 / nm (the reference's table holds no others). It is the
        amplitude anywhere up to reach(t) that counts, also for a thinner specimen."""
        n = int(math.ceil(self.reach(t) / self.L)) if BEAMS == "reach" else self.nt
        if not hasattr(self, "_kept"):
            self._kept = {}
        if n not in self._kept:
            a = np.max([np.abs(self.node(i, j)[:n + 1]).max(0) for i, j in ((0, 0), (6, 0), (0, 6), (-6, -6))], axis=0)
            self._kept[n] = ((a > 2e-3) & (self.kp <= 14.0)) | (self.kp < 1e-9)
        return self._kept[n]

    def _kick(self, cm):
        """First-order (Floquet-Magnus) correction for the positions of the atomic planes within the zone period:
        exit waves are exp(-iA) S exp(iA) with A = sigma * sum_planes V_plane (1/2 - z_plane / L)."""
        from tem_twin3.atomistic import SliceCell
        from tem_twin3.crystal import fe, K_V
        sc = SliceCell(cm.st, self.zone)
        z = np.minimum((sc.pos[:, 2] / sc.dz).astype(int), sc.nslice - 1) / sc.nslice
        r = sc.pos[:, :2] @ sc.p / 10                                       # in-plane positions (nm, zone frame)
        g = self.gz[:, None, :2] - self.gz[None, :, :2]
        s2 = (np.sum(g * g, -1)) / 400.0                                    # (|g|/2)^2 in 1/A^2
        A = np.zeros(s2.shape, complex)
        for i in range(len(r)):
            A += (0.5 - z[i]) * sc.occ[i] * fe(sc.el[i], np.sqrt(s2)) * np.exp(-sc.B[i] * s2 - 2j * math.pi * (g @ r[i]))
        A *= cm.sigma * (1 + 1j * P.ABSORB) * K_V / sc.area / 10            # V A -> V nm
        return P.expm(-1j * A), P.expm(1j * A)

    def amplitudes(self, t, tx, ty):
        """Amplitudes (points, kept beams) and the total intensity in the kept beams, at thicknesses t (nm) and beam
        tilts tx, ty (mrad, zone frame): linear between the nodes of the table."""
        kb = np.nonzero(self.kept(float(t.max())))[0]
        u, v = tx / self.STEP, ty / self.STEP
        i0, j0 = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = (u - i0), (v - j0)
        k = np.clip(t / self.L, 0, self.nt - 1e-6)
        k0 = k.astype(int)
        f = k - k0
        W, S = np.zeros((len(t), len(kb)), np.complex64), np.zeros(len(t))
        for ci, cj in np.unique(np.stack([i0, j0], 1), axis=0):
            m = (i0 == ci) & (j0 == cj)
            for di, dj, w in ((0, 0, (1 - fu[m]) * (1 - fv[m])), (1, 0, fu[m] * (1 - fv[m])), (0, 1, (1 - fu[m]) * fv[m]),
                              (1, 1, fu[m] * fv[m])):
                N = self.node(int(ci) + di, int(cj) + dj)[:, kb]
                I = np.sum(np.abs(N) ** 2, 1)
                a, b = (w * (1 - f[m]))[:, None], (w * f[m])[:, None]
                W[m] += a * N[k0[m]] + b * N[k0[m] + 1]
                S[m] += a[:, 0] * I[k0[m]] + b[:, 0] * I[k0[m] + 1]
        return W, S, kb


def crystal_wave(comp, ctx, c, n, kv, lam, sigma, px, zones, tmax=260.0):
    """Exit wave and incoherent intensity of a single-crystal / bicrystal specimen on a window."""
    from tem_twin3.multiscale.defects import Dislocation, StackingFault, column_fault_depth
    x = (np.arange(n) - (n - 1) / 2) * D
    up, coarse, nc = coarse_grid(n, CRYSTAL_GRID, cubic=True)
    sd, v = ctx.field(comp.thickness.parts, comp.thickness.edge_scale(), key="crystal")
    t = np.asarray(comp.thickness.combine(sd, v, D), np.float64)
    if comp.bending is not None:
        fx = ctx.field(lambda X, Y: comp.bending.tilt(X, Y)[0], 400.0, key="bx")
        fy = ctx.field(lambda X, Y: comp.bending.tilt(X, Y)[1], 400.0, key="by")
    else:
        fx = fy = np.zeros((n, n))

    tc, thx, thy = np.clip(coarse(t), 0, None), coarse(fx), coarse(fy)
    X, Y = np.meshgrid(c[0] + x, c[1] + x)
    psi = np.ones((n, n), np.complex64)
    inc = np.zeros((n, n), np.float32)
    for dom in comp.domains:
        mask = t > 0.05
        if dom.region is not None:
            mask &= ctx.field(dom.region, 400.0, key=("region", dom.domain)) > 0
        if not mask.any():
            continue
        za = zones.setdefault(dom.domain, None) or ZoneAmplitudes(dom, kv, sigma, tmax)
        zones[dom.domain] = za
        R = dom.R_c
        B = np.stack([TAU[0] - thx, TAU[1] - thy, np.ones_like(thx)], -1) @ R
        B /= np.linalg.norm(B, axis=-1, keepdims=True)
        W, tot, kb = za.amplitudes(tc.ravel(), (B @ za.E[0]).ravel() * 1e3, (B @ za.E[1]).ravel() * 1e3)
        gb = za.gz[kb] @ za.E @ R.T
        kp = np.hypot(gb[:, 0], gb[:, 1])
        keep = np.nonzero(kp < min(0.45 / D, 0.5 / px))[0]
        res = np.sum(np.abs(W[:, keep]) ** 2, 1)
        ic = np.clip(tot - res, 0, None) + BG * np.clip(1 - tot, 0, 1)
        ds = dom.defects.near(c[0] + x[0], c[1] + x[0], c[0] + x[-1], c[1] + x[-1], margin=150.0) if dom.defects is not None else []
        disl = [d for d in ds if isinstance(d, Dislocation)]
        faults = []
        for d in ds:
            if isinstance(d, StackingFault):
                z, inside = column_fault_depth(d, X, Y)
                m = inside & (z > 0) & (z < t)
                if m.any():
                    faults.append((m, np.clip(z[m] / np.maximum(t[m], 1e-6), 0, 1).astype(np.float32), d.R))
        u = None
        if disl:
            u = dom.defects.displacement(np.stack([X.ravel(), Y.ravel(), t.ravel() / 2], -1), disl).reshape(n, n, 3)
        acc = np.zeros((n, n), np.complex64)
        ox, oy = c[0] - dom.origin[0], c[1] - dom.origin[1]
        for b in keep:
            a = up(W[:, b].reshape(nc, nc)).astype(np.complex64)
            a *= np.exp(2j * math.pi * gb[b, 0] * (x + ox)).astype(np.complex64)[None, :]
            a *= np.exp(2j * math.pi * gb[b, 1] * (x + oy)).astype(np.complex64)[:, None]
            if u is not None:
                a *= np.exp(-2j * math.pi * (u @ gb[b])).astype(np.complex64)
            for m, fr, Rf in faults:
                a[m] *= fr + (1 - fr) * np.exp(-2j * math.pi * float(gb[b] @ Rf))
            acc += a
        psi[mask] = acc[mask]
        inc[mask] = up(ic.reshape(nc, nc))[mask]
    if comp.glue is not None:
        gm = ctx.field(comp.glue[1], 200.0, key="glue") > 0
        if gm.any():
            g = comp.glue[0]
            fw = FilmWave(g.mat, g.t0, g.seed, g.cryst, kv, lam, sigma)
            w = fw.wave(film_thickness(g, ctx), None if TEXTURE == "procedural" else np.zeros((n, n), np.float32), c, n)
            psi[gm], inc[gm] = w[gm], 0
    return psi, inc


def assign_grains(gr, x, y):
    """Grain cell (i, j) and distance to the nearest grain boundary on the grid x, y: power-weighted Voronoi cells, with
    the seeds of the cells in view computed once and only the competing ones compared."""
    I = np.arange(int(np.floor(x[0] / gr.c)) - 2, int(np.floor(x[-1] / gr.c)) + 3)
    J = np.arange(int(np.floor(y[0] / gr.c)) - 2, int(np.floor(y[-1] / gr.c)) + 3)
    ii, jj = (a.ravel() for a in np.meshgrid(I, J, indexing="ij"))
    sx, sy, w = gr.seeds(ii, jj)
    xc, yc = np.linspace(x[0], x[-1], 24), np.linspace(y[0], y[-1], 24)
    p = (xc[None, None, :] - sx[:, None, None]) ** 2 + (yc[None, :, None] - sy[:, None, None]) ** 2 - w[:, None, None]
    second = np.partition(p, 1, axis=0)[1]
    reach = 1.5 * (xc[1] - xc[0]) * 2 * (np.hypot(np.ptp(sx), np.ptp(sy)) + 1)
    q = np.nonzero((p - second).min((1, 2)) < reach)[0]
    shape = (len(y), len(x))
    best, sec = np.full(shape, np.inf), np.full(shape, np.inf)
    b1, b2 = np.zeros(shape, np.int32), np.zeros(shape, np.int32)
    order = q[np.argsort((p[q] - second).min((1, 2)))]
    for k in order:
        d = ((x - sx[k]) ** 2)[None, :] + ((y - sy[k]) ** 2 - w[k])[:, None]
        lo = d < best
        mid = ~lo & (d < sec)
        if lo.any():
            sec[lo], b2[lo] = best[lo], b1[lo]
            best[lo], b1[lo] = d[lo], k
        if mid.any():
            sec[mid], b2[mid] = d[mid], k
    dist = (sec - best) / (2 * (np.hypot(sx[b2] - sx[b1], sy[b2] - sy[b1]) + 1e-9))
    return ii[b1], jj[b1], dist


def grain_wave(comp, ctx, c, n, kv, lam, sigma, px):
    """Exit wave of a polycrystal: in every grain independent two-beam solutions for all excited reflections (the
    mesoscale model), amplitudes on a coarse grid (they follow thickness and bending) times plane-wave carriers."""
    from tem_twin3.multiscale.beams import reflection_set
    x = (np.arange(n) - (n - 1) / 2) * D
    t = np.asarray(comp.thickness.combine(*ctx.field(comp.thickness.parts, comp.thickness.edge_scale(), key="poly"), D), np.float64)
    if comp.bending is not None:
        fx = ctx.field(lambda X, Y: comp.bending.tilt(X, Y)[0], 400.0, key="pbx")
        fy = ctx.field(lambda X, Y: comp.bending.tilt(X, Y)[1], 400.0, key="pby")
    else:
        fx = fy = np.zeros((n, n))
    gi, gj, dist = assign_grains(comp.grains, c[0] + x, c[1] + x)
    up, coarse, nc = coarse_grid(n, 8, cubic=True)
    tc, cx, cy = np.clip(coarse(t), 0, None).ravel(), coarse(fx).ravel(), coarse(fy).ravel()
    psi = np.ones((n, n), np.complex64)
    inc = np.zeros((n, n), np.float32)
    kmax = min(0.45 / D, 0.5 / px)
    for i, j in np.unique(np.stack([gi.ravel(), gj.ravel()], 1), axis=0):
        m = (gi == i) & (gj == j) & (t > 0.05)
        if not m.any():
            continue
        r, q = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
        bx = (slice(r[0], r[-1] + 1), slice(q[0], q[-1] + 1))
        mat = comp.grains.phases[int(comp.grains.phase_index(i, j))][0]
        rs = reflection_set(mat, kv)
        Gb = rs.beam_frame(comp.grains.orientation(i, j))
        idx = rs.active(Gb, (1e3 * TAU[0], 1e3 * TAU[1]), tilt_range=float(max(np.abs(fx[m]).max(), np.abs(fy[m]).max())) + 1e-3, t_max=float(t[m].max()))
        mu0 = 0.35 * mat.mu_per_nm(kv, 120.0)
        base = np.exp(1j * sigma * mat.V0 * t[bx] - 0.5 * mu0 * t[bx]).astype(np.complex64)
        mb = m[bx]
        if not len(idx):
            psi[bx][mb] = base[mb]
            continue
        s = rs.excitation(Gb, (1e3 * TAU[0], 1e3 * TAU[1]), tilt=(cx, cy))[:, idx]
        p0, pg = rs.amplitudes(idx, s, tc)
        gp = Gb[idx, :2]
        res = np.hypot(gp[:, 0], gp[:, 1]) < kmax
        sx, sy, _ = comp.grains.seeds(np.array([i]), np.array([j]))
        u, v = c[0] + x[bx[1]] - float(sx[0]), c[1] + x[bx[0]] - float(sy[0])
        acc = up(p0.reshape(nc, nc), bx).astype(np.complex64)
        for k in np.nonzero(res)[0]:
            acc += up(pg[:, k].reshape(nc, nc), bx).astype(np.complex64) * np.exp(2j * math.pi * gp[k, 0] * u).astype(np.complex64)[None, :] \
                * np.exp(2j * math.pi * gp[k, 1] * v).astype(np.complex64)[:, None]
        psi[bx][mb] = (acc * base)[mb]
        if (~res).any():
            inc[bx][mb] = (up(np.sum(np.abs(pg[:, ~res]) ** 2, 1).reshape(nc, nc), bx) * np.exp(-mu0 * t[bx]))[mb]
    if comp.segregation:
        sg = comp.segregation
        w = float(sg.get("width_nm", 0.6))
        m = (dist < w + D) & (t > 0.05)
        dV = sg.get("delta_V0", 6.0) * float(sg.get("fraction", 0.3))
        psi[m] *= np.exp(1j * sigma * dV * np.exp(-(dist[m] / max(w, 1e-3)) ** 2) * t[m]).astype(np.complex64)
    return psi, inc, t, dist


def coarse_grid(n, q, cubic=False):
    """(up, coarse, nodes): linear or cubic interpolation between a grid of every q-th point and the window, as products
    with sparse-in-effect interpolation matrices."""
    nc = (n - 1) // q + (4 if cubic else 2)
    o = 1 if cubic else 0                                                   # cubic: one extra node on either side
    i0 = np.arange(n) // q
    f = (np.arange(n) - i0 * q) / q
    if cubic:
        w = (-f * (f - 1) * (f - 2) / 6, (f + 1) * (f - 1) * (f - 2) / 2, -(f + 1) * f * (f - 2) / 2, (f + 1) * f * (f - 1) / 6)
    else:
        w = (1 - f, f)
    A = np.zeros((n, nc))
    for k, v in enumerate(w):
        A[np.arange(n), i0 + k] += v
    Ar = A.astype(np.float32)

    def up(a, bx=(slice(None), slice(None))):
        M = A if a.dtype in (np.float64, np.complex128) else Ar
        L, R = M[bx[0]], M[bx[1]].T
        return (L @ a.real) @ R + 1j * ((L @ a.imag) @ R) if np.iscomplexobj(a) else (L @ a) @ R

    def coarse(a):
        p = np.pad(a, ((o * q, 2 * q), (o * q, 2 * q)), mode="reflect", reflect_type="odd")
        return p[:nc * q:q, :nc * q:q]
    return up, coarse, nc


def complexion_texture(comp, psi, inc, t, dist, c, n, kv, lam, sigma):
    """Amorphous intergranular film of a polycrystal: the mesoscale model draws it without texture."""
    x = (np.arange(n) - (n - 1) / 2) * D
    X, Y = np.meshgrid(c[0] + x, c[1] + x)
    w = float(comp.complexion.get("width_nm", 1.0))
    m = (dist < w / 2 + 0.5 * D) & (t > 0.05)
    if not m.any():
        return psi, inc
    f = np.clip(0.5 + (w / 2 - dist[m]) / D, 0, 1)
    inc[m] *= 1 - f
    mat, tm = comp.cx_mat, t[m]
    T = texture_tile(mat, 10.0, comp.seed)
    N = T.shape[0]
    fx, fy = X[m] / D, Y[m] / D
    i, j = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    ax, ay = fx - i, fy - j
    dV = (T[j % N, i % N] * (1 - ax) + T[j % N, (i + 1) % N] * ax) * (1 - ay) \
        + (T[(j + 1) % N, i % N] * (1 - ax) + T[(j + 1) % N, (i + 1) % N] * ax) * ay
    mu = mat.mu_per_nm(kv, min(120.0, lam * 0.5 / D * 1e3))
    a = np.exp(1j * sigma * (mat.V0 * tm + np.sqrt(np.clip(tm / 10.0, 0, None)) * dV) - 0.5 * mu * tm)
    psi = psi.astype(np.complex64)
    psi[m] = psi[m] * (1 - f) + a * f
    return psi, inc


# ------------------------------------------------------------------------------------------------ the generator
def generate(desc):
    from tem_twin3.multiscale import components as C
    fr, o = desc["frame"], desc["optics"]
    n, px, kv = fr["n"], fr["px_nm"], float(o["kv"])
    tem = hd._tem_for(desc)
    rng = np.random.default_rng(0)
    optics = tem.optics()
    lens = P.Lens(optics)
    lam = lens.lam
    sp = tem.specimen
    from tem_twin3.crystal import sigma_per_VA
    sigma = sigma_per_VA(kv) * 10
    kind = {type(c): c for c in sp.components}
    parts, cry, poly = kind.get(C.Particles), kind.get(C.CrystalDomains), kind.get(C.Polycrystal)
    film = next((c for c in sp.components if isinstance(c, C.AmorphousLayer)), None)
    nw = lens.window(PATCH, px, D)
    out = np.zeros((n, n), np.float32)
    pw = ParticleWaves(parts, kv, lam, sigma) if parts is not None else None
    fw = FilmWave(film.mat, film.t0, film.seed, film.cryst, kv, lam, sigma) if film is not None else None
    zones = {}
    half = nw * D / 2
    plist = []
    d_film = None
    if parts is not None:
        h = n * px / 2 + half
        plist = parts.in_rect(fr["x_nm"] - h, fr["y_nm"] - h, fr["x_nm"] + h, fr["y_nm"] + h)
        d_film = without_particles(desc)
    for qi in range(n // (2 * PATCH)):
        for qj in range(n // (2 * PATCH)):
            inc0 = dV = None
            if fw is not None and cry is None and TEXTURE != "procedural":
                mw = MesoWave.quadrant(desc, lens, qi, qj)
                F, inc0 = mw.load(desc if parts is None else d_film)
                dV = fw.split(F, mw.d0)[1]
                if FILM == "exact":
                    fw.mu_lost = sigma ** 2 * missing_band(film.mat, mw.tile_pixel())
                if inc0 is not None:
                    inc0 = inc0 * np.maximum(np.abs(F), 0.6) ** (2 * (fw.mu / fw.mu0 - 1))
            for a in range(2):
                for b in range(2):
                    i0, j0 = (2 * qi + a) * PATCH, (2 * qj + b) * PATCH
                    c = hd.patch_centre(desc, i0, j0, PATCH)
                    ctx = geometry(sp, optics, c, nw, px)
                    if cry is not None:
                        psi, inc = crystal_wave(cry, ctx, c, nw, kv, lam, sigma, px, zones, float(desc["maps"]["thickness_nm"].max()) + 12.0)
                        if fw is not None:                                  # amorphous surface layer of the crystal
                            T = texture_window(texture_tile(film.mat, film.t0, film.seed), c, nw)
                            w = fw.wave(film_thickness(film, ctx), T, c, nw)
                            psi, inc = psi * w, inc * np.abs(w) ** 2
                    elif poly is not None:
                        psi, inc, tp, dist = grain_wave(poly, ctx, c, nw, kv, lam, sigma, px)
                        if poly.complexion:
                            psi, inc = complexion_texture(poly, psi, inc, tp, dist, c, nw, kv, lam, sigma)
                    else:
                        psi = fw.wave(film_thickness(film, ctx), None if dV is None else (mw.texture if FILM == "exact" else mw.to)(dV, c, nw), c, nw)
                        inc = None if inc0 is None else mw.to(inc0, c, nw)
                        if plist:
                            bg = np.zeros((nw, nw), np.float32)
                            psi = np.asarray(psi, np.complex64)
                            att = np.abs(psi) ** 2                          # the film also attenuates the particles' background
                            add_particles(pw, psi, bg, c, nw, plist, px)
                            bg *= att
                            inc = bg if inc is None else inc + bg
                    out[i0:i0 + PATCH, j0:j0 + PATCH] = P.camera(lens.image(psi, D, inc), D, PATCH, px)
    return out + ((float(np.clip(DITHER_CRYSTAL * out.std(), DITHER, 10 * DITHER)) if cry is not None else DITHER) * rng.standard_normal(out.shape)).astype(np.float32)
