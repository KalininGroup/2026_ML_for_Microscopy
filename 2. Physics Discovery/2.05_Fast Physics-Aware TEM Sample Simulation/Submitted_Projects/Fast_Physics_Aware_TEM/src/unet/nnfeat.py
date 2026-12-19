"""Network inputs for one patch: everything from hd.patch_input and the specimen geometry in description["spec"].

Grid: NW x NW points of spacing D0 (the mesoscale wave's), rows towards +y, centred on the patch centre.
Channels: Re, Im of the mesoscale exit wave; its incoherent intensity; projected potential of the atom-built crystals per
unit thickness; their kinematic exit wave per unit thickness (Re, Im); their thickness; lattice tilt (x, y); extra film
absorption at the atomic level's collection angle; texture phase of thin amorphous layers that the mesoscale wave lacks."""
import math
import sys
from pathlib import Path
import numpy as np
import scipy.fft as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlm3 import hrtem_desc as hd  # noqa: E402
import hkgen as G  # noqa: E402
import hkphys as P  # noqa: E402

NW, PATCH, CH = 608, 256, 11
D0 = hd.PX_NM / 1.5
NT, D = 864, 0.04                  # the reference's window for a 256 px patch
X0 = (np.arange(NW) - (NW - 1) / 2) * D0
VN, TN, WN = 20.0, 30.0, 10.0      # units: 20 V, 30 nm, 10 mrad


def to_d0(a):
    """A field on a D grid (any size, centred) -> the D0 grid: band limit of the D0 grid, then sinc interpolation."""
    n = a.shape[0]
    k = np.abs(np.fft.fftfreq(n, D))
    w = np.clip((0.5 / D0 - k) / 0.4, 0, 1)
    a = sf.ifft2(sf.fft2(a.astype(np.complex64)) * (w[None] * w[:, None]).astype(np.float32))
    A = P.sinc_matrix(np.clip(X0, -(n - 1) / 2 * D, (n - 1) / 2 * D), -(n - 1) / 2 * D, D, n)
    return (A @ a.real) @ A.T + 1j * ((A @ a.imag) @ A.T)


def meso_wave(desc, i0, j0):
    with G.no_image():
        w = hd.patch_input(desc, i0 - 8, j0 - 8, PATCH + 16)["wave"]
    n, d = w["window_n"], w["window_px_nm"]
    psi = w["psi"][::-1]
    inc = np.zeros(psi.shape, np.float32) if w["incoherent"] is None else w["incoherent"][::-1]
    if (n - NW) % 2 == 0 and n >= NW:
        s = (n - NW) // 2
        return psi[s:s + NW, s:s + NW].copy(), inc[s:s + NW, s:s + NW].copy()
    A = P.sinc_matrix(np.clip(X0, -(n - 1) / 2 * d, (n - 1) / 2 * d), -(n - 1) / 2 * d, d, n)
    return (A @ psi.real) @ A.T + 1j * ((A @ psi.imag) @ A.T), (A @ inc) @ A.T


class FrameWave:
    """Mesoscale wave of a whole frame in one window (second track: the texture then has that window's period)."""

    def __init__(self, desc):
        n = desc["frame"]["n"]
        w = hd.patch_input(desc, -12, -12, n + 24)["wave"]
        self.n, self.d, self.c = w["window_n"], w["window_px_nm"], (desc["frame"]["x_nm"], desc["frame"]["y_nm"])
        self.psi = w["psi"][::-1].copy()
        self.inc = np.zeros(self.psi.shape, np.float32) if w["incoherent"] is None else w["incoherent"][::-1].copy()

    def at(self, c):
        A, B = (P.sinc_matrix(X0 + c[k] - self.c[k], -(self.n - 1) / 2 * self.d, self.d, self.n) for k in (0, 1))
        return (B @ self.psi.real) @ A.T + 1j * ((B @ self.psi.imag) @ A.T), (B @ self.inc) @ A.T


def particle_fields(pw, plist, c, v, K, tc):
    sinc = np.sinc
    for p in plist:
        bx, by = p.x - c[0], p.y - c[1]
        r = 0.5 * p.extent + 0.3
        j0, j1 = np.searchsorted(X0, [bx - r, bx + r])
        i0, i1 = np.searchsorted(X0, [by - r, by + r])
        if j1 <= j0 or i1 <= i0:
            continue
        x, y = X0[j0:j1] - bx, X0[i0:i1] - by
        XX, YY = np.meshgrid(x, y)
        for role, mat, Rc, b, minus in pw.bodies(p):
            z0, z1 = b.chord(XX, YY)
            z0, z1 = np.where(z1 > z0, z0, 0.0), np.where(z1 > z0, z1, 0.0)
            pieces = [(z0, z1)]
            if minus is not None:
                a0, a1 = minus.chord(XX, YY)
                hit = a1 > a0
                pieces = [(z0, np.where(hit, a0, z1)), (np.where(hit, a1, 0.0), np.where(hit, z1, 0.0))]
            cm = G.crystal_model(mat, pw.kv, pw.sigma)
            g = cm.G @ Rc.T
            h = cm.hkl
            kp = np.hypot(g[:, 0], g[:, 1])
            V = cm.V[h[:, 0] + cm.r[0], h[:, 1] + cm.r[1], h[:, 2] + cm.r[2]]
            s = -(g[:, 2] + 0.5 * pw.lam * kp ** 2)
            tm = max(float((z1 - z0).max()), 1.0)
            amp = np.abs(V) * np.maximum(np.minimum(1, 1 / (math.pi * np.abs(s) * tm + 1e-9)), np.minimum(1, 1 / (math.pi * np.abs(g[:, 2]) * tm + 1e-9)))
            m = (kp < 8.3) & (amp > 0.25) & np.any(h != 0, axis=1)
            q = np.nonzero(m)[0]
            q = q[np.argsort(-amp[q])][:70]
            zt = float(z1.max())
            for za, ze in pieces:
                t = ze - za
                ok = t > 1e-3
                if not ok.any():
                    continue
                vv, kk = np.zeros(t.shape, np.complex64), np.zeros(t.shape, np.complex64)
                for a in q:
                    e = np.exp(2j * math.pi * g[a, 0] * x)[None, :] * np.exp(2j * math.pi * g[a, 1] * y)[:, None] * V[a]
                    vv += (e * np.exp(1j * math.pi * g[a, 2] * (za + ze)) * sinc(g[a, 2] * t)).astype(np.complex64)
                    kk += (e * np.exp(1j * math.pi * (2 * g[a, 2] * ze + s[a] * t - pw.lam * kp[a] ** 2 * (zt - ze))) * sinc(s[a] * t)).astype(np.complex64)
                sl = (slice(i0, i1), slice(j0, j1))
                v[sl] += np.where(ok, vv.real * t, 0)
                K[sl] += np.where(ok, kk * t, 0)
                tc[sl] += np.where(ok, t, 0)


def crystal_fields(comp, ctx, c, kv, lam, sigma, v, K, tc, thx, thy):
    from tem_twin3.multiscale.defects import Dislocation, StackingFault, column_fault_depth
    t = np.asarray(comp.thickness.combine(*ctx.field(comp.thickness.parts, comp.thickness.edge_scale(), key="crystal"), D0), np.float64)
    if comp.bending is not None:
        fx = ctx.field(lambda X, Y: comp.bending.tilt(X, Y)[0], 400.0, key="bx")
        fy = ctx.field(lambda X, Y: comp.bending.tilt(X, Y)[1], 400.0, key="by")
    else:
        fx = fy = np.zeros((NW, NW))
    X, Y = np.meshgrid(c[0] + X0, c[1] + X0)
    for dom in comp.domains:
        m = t > 0.05
        if dom.region is not None:
            m &= ctx.field(dom.region, 400.0, key=("region", dom.domain)) > 0
        if comp.glue is not None:
            m &= ~(ctx.field(comp.glue[1], 200.0, key="glue") > 0)
        if not m.any():
            continue
        cm = G.crystal_model(dom.mat, kv, sigma)
        E = np.array(dom.mat.structure.zone_frame(dom.zone))
        _, gz, kp, Vm = cm.zone_beams(E, 8.3)
        V = Vm[:, 0]
        gb = gz @ E @ dom.R_c.T
        ds = dom.defects.near(c[0] + X0[0], c[1] + X0[0], c[0] + X0[-1], c[1] + X0[-1], margin=150.0) if dom.defects is not None else []
        disl = [d for d in ds if isinstance(d, Dislocation)]
        u = dom.defects.displacement(np.stack([X.ravel(), Y.ravel(), t.ravel() / 2], -1), disl).reshape(NW, NW, 3) if disl else None
        faults = []
        for d in ds:
            if isinstance(d, StackingFault):
                z, inside = column_fault_depth(d, X, Y)
                q = inside & (z > 0) & (z < t)
                if q.any():
                    faults.append((q, np.clip(z[q] / np.maximum(t[q], 1e-6), 0, 1), d.R))
        vv, kk = np.zeros((NW, NW), np.complex64), np.zeros((NW, NW), np.complex64)
        for a in range(1, len(V)):
            if abs(V[a]) < 0.15:
                continue
            e = (np.exp(2j * math.pi * gb[a, 0] * (X0 + c[0] - dom.origin[0]))[None, :] * np.exp(2j * math.pi * gb[a, 1] * (X0 + c[1] - dom.origin[1]))[:, None] * V[a]).astype(np.complex64)
            if u is not None:
                e = e * np.exp(-2j * math.pi * (u @ gb[a])).astype(np.complex64)
            for q, fr, Rf in faults:
                e[q] *= (fr + (1 - fr) * np.exp(-2j * math.pi * float(gb[a] @ Rf))).astype(np.complex64)
            s = -0.5 * lam * kp[a] ** 2 - gb[a, 0] * fx - gb[a, 1] * fy
            vv += e
            kk += (e * np.exp(1j * math.pi * s * t) * np.sinc(s * t)).astype(np.complex64)
        v[m], K[m], tc[m] = (vv.real * t)[m], (kk * t)[m], t[m]
        thx[m], thy[m] = fx[m], fy[m]


def thin_texture(sp, optics, c, kv, lam, sigma, film, poly, cry):
    """Phase of amorphous layers whose texture the mesoscale wave does not have: grain-boundary film, surface layer."""
    n = NT + 40
    ctx = G.geometry(sp, optics, c, n, hd.PX_NM)
    if poly is not None and poly.complexion:
        x = (np.arange(n) - (n - 1) / 2) * D
        t = np.asarray(poly.thickness.combine(*ctx.field(poly.thickness.parts, poly.thickness.edge_scale(), key="poly"), D))
        dist = G.assign_grains(poly.grains, c[0] + x, c[1] + x)[2]
        f = np.clip(0.5 + (float(poly.complexion.get("width_nm", 1.0)) / 2 - dist) / D, 0, 1) * (t > 0.05)
        if not f.any():
            return None
        dV = G.texture_window(G.texture_tile(poly.cx_mat, 10.0, poly.seed), c, n)
        return to_d0(f * sigma * np.sqrt(np.clip(t / 10.0, 0, None)) * dV).real
    if cry is not None and film is not None:
        t = G.film_thickness(film, ctx)
        return to_d0(sigma * np.sqrt(np.clip(t / film.t0, 0, None)) * G.texture_window(G.texture_tile(film.mat, film.t0, film.seed), c, n)).real
    return None


def features(desc, i0, j0, frame=None):
    """(channels (CH, NW, NW) float32, mask (NW, NW): where the network may change the mesoscale wave)."""
    from tem_twin3.crystal import sigma_per_VA
    from tem_twin3.multiscale import components as C
    from tem_twin3.multiscale.context import RenderContext
    from tem_twin3.multiscale.wave import Window
    kv = float(desc["optics"]["kv"])
    c = hd.patch_centre(desc, i0, j0, PATCH)
    psi, inc = meso_wave(desc, i0, j0) if frame is None else frame.at(c)
    tem = hd._tem_for(desc)
    sp, optics = tem.specimen, tem.optics()
    lam, sigma = optics["lam_nm"], sigma_per_VA(kv) * 10
    kind = {type(q): q for q in sp.components}
    parts, cry, poly, film = (kind.get(q) for q in (C.Particles, C.CrystalDomains, C.Polycrystal, C.AmorphousLayer))
    ctx = RenderContext(optics, c, Window(0.0, 0.0, NW, D0), hd.PX_NM, "meso", (0.0, 0.0), seed=sp.seed)
    F = np.zeros((CH, NW, NW), np.float32)
    v, K, tc = np.zeros((NW, NW)), np.zeros((NW, NW), complex), np.zeros((NW, NW))
    if parts is not None:
        pw = G.ParticleWaves(parts, kv, lam, sigma)
        h = NW * D0 / 2
        particle_fields(pw, [p for p in parts.in_rect(c[0] - h, c[1] - h, c[0] + h, c[1] + h) if pw.atomic(p)], c, v, K, tc)
    if cry is not None:
        crystal_fields(cry, ctx, c, kv, lam, sigma, v, K, tc, F[7], F[8])
    q = np.maximum(tc, 1e-3)
    F[0], F[1], F[2], F[3], F[4], F[5], F[6] = psi.real, psi.imag, inc, v / q / VN, K.real / q / VN, K.imag / q / VN, tc / TN
    F[7:9] *= 1e3 / WN
    if film is not None:
        if film.geom is not None:
            t = film.geom.combine(*ctx.field(film.geom.parts, film.geom.edge_scale(), key="film"), D0)
        else:
            t = ctx.field(lambda X, Y: film.thickness_fn(X, Y, D0), film.scale, key="film")
        F[9] = 5 * (film.mat.mu_per_nm(kv, min(120.0, lam * 0.5 / D * 1e3)) - film.mat.mu_per_nm(kv, 120.0)) * np.clip(t, 0, None)
    tex = thin_texture(sp, optics, c, kv, lam, sigma, film, poly, cry)
    mask = np.ones((NW, NW), np.float32)
    if tex is not None:
        F[10] = tex
    if poly is not None:                                                    # the reference draws grains with the mesoscale model
        mask[:] = 0
        if tex is not None:
            mask = np.clip(4 * P.ndi.uniform_filter((np.abs(F[10]) > 1e-3).astype(np.float32), 9), 0, 1)
    return F, mask
