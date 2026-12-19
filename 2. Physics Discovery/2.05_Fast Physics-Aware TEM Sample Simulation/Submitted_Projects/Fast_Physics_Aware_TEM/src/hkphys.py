"""Wave-optics building blocks of the generator: no multislice, no calls into the twin's renderers.

smatrix_table : many-beam dynamical diffraction of a perfect crystal in any orientation (scattering matrix
                exp(i M dt) in the basis of the excited beams), amplitudes versus thickness
Lens          : objective lens (Cs, defocus, partial coherence) and the camera sampling of the twin
Resampler     : band-limited (Kaiser-sinc) resampling of a wave from one square grid to another
"""
import math
import numpy as np
import scipy.fft as sf
from scipy import ndimage as ndi
from scipy.linalg import expm

ABSORB = 0.08                      # ratio absorptive / elastic potential in the reference


def good_size(x):
    n = int(math.ceil(x))
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def wavelength_nm(kv):
    e = kv * 1e3
    return 12.2639 / math.sqrt(e + 0.97845e-6 * e * e) / 10


# ------------------------------------------------------------------------------------------------ lens and camera
class Lens:
    def __init__(self, o):
        self.lam, self.df, self.Cs = o["lam_nm"], o["df_nm"], o["Cs_nm"]
        self.ill, self.delta = o["illum_rad"], o["delta_nm"]
        self.A1, self.phi1 = o.get("A1_nm", 0.0), o.get("phiA1", 0.0)
        self.A2, self.phi2 = o.get("A2_nm", 0.0), o.get("phiA2", 0.0)
        self.tau = [v * 1e-3 for v in o.get("tau_mrad", (0.0, 0.0))]
        self.optics = dict(o)
        self._H = {}

    def info_limit(self):
        return (4.0 / (math.pi * self.lam * max(self.delta, 0.5)) ** 2) ** 0.25

    def deloc(self, k):
        return self.lam * (abs(self.df) + self.A1) * k + self.Cs * self.lam ** 3 * k ** 3

    def window(self, size, px, d):
        """Grid points of the reference computation around a patch of size px (1.3 x field + delocalisation)."""
        f = size * px
        return good_size((1.3 * f + 2 * min(self.deloc(min(0.5 / px, self.info_limit())), f)) / d)

    def H(self, n, d):
        if (n, d) not in self._H:
            k = np.fft.fftfreq(n, d)
            self._H = {(n, d): self.at(k[None, :], k[:, None])}
        return self._H[(n, d)]

    def at(self, kx, ky):
        """Transfer function at spatial frequencies (1/nm)."""
        lam, Cs, (tx, ty) = self.lam, self.Cs, self.tau
        k2 = kx * kx + ky * ky
        r = np.sqrt(k2)
        ph = np.arctan2(ky, kx) if self.A1 or self.A2 else 0.0
        df = self.df + (self.A1 * np.cos(2 * (ph - self.phi1)) if self.A1 else 0.0)
        chi = math.pi * lam * df * k2 + 0.5 * math.pi * Cs * lam ** 3 * k2 * k2
        if tx or ty:                                                        # beam tilt: coma, and astigmatism and defocus from it
            kt = kx * tx + ky * ty
            ar, ai = self.A2 * math.cos(3 * self.phi2), self.A2 * math.sin(3 * self.phi2)
            pr, pi = ar * tx + ai * ty, ai * tx - ar * ty
            chi = chi + math.pi * Cs * (2 * lam ** 2 * k2 * kt + 2 * lam * kt * kt + lam * k2 * (tx * tx + ty * ty)) \
                + 2 * math.pi * lam * (pr * (kx * kx - ky * ky) + 2 * pi * kx * ky)
        if self.A2:
            chi = chi + (2 * math.pi / 3) * self.A2 * lam ** 2 * k2 * r * np.cos(3 * (ph - self.phi2))
        sp = math.pi * self.ill * (Cs * lam ** 2 * k2 * r + df * r)
        env = np.exp(-sp * sp - 0.5 * math.pi ** 2 * lam ** 2 * self.delta ** 2 * k2 * k2)
        return (np.exp(-1j * chi) * env).astype(np.complex64)

    def image(self, psi, d, inc=None):
        a = sf.ifft2(sf.fft2(psi.astype(np.complex64)) * self.H(psi.shape[0], d))
        I = a.real ** 2 + a.imag ** 2
        return I if inc is None else I + inc


def camera(I, d, size, px):
    """Intensity on a window grid (rows towards +y) -> size x size camera pixels (rows towards -y)."""
    k = px / d
    if k > 1.05:
        I = ndi.uniform_filter(I, size=int(round(k)), mode="nearest")
    c = (np.arange(size) - (size - 1) / 2) * px
    x0 = -(I.shape[0] - 1) / 2 * d
    u, v = (c - x0) / d, (-c - x0) / d
    U, V = np.meshgrid(u, v)
    return ndi.map_coordinates(I, [V, U], order=1, mode="nearest").astype(np.float32)


def sinc_matrix(xt, x0, d0, n0, half=14, beta=9.0):
    """Interpolation matrix (len(xt), n0) from samples at x0 + i d0 to the points xt: Kaiser-windowed sinc."""
    p = (np.asarray(xt, float) - x0) / d0
    j = np.floor(p).astype(int)[:, None] + np.arange(-half, half + 2)[None, :]   # only the samples inside the window
    u = p[:, None] - j
    v = np.sinc(u) * np.where(np.abs(u) < half, np.i0(beta * np.sqrt(np.clip(1 - (u / half) ** 2, 0, None))) / np.i0(beta), 0.0)
    ok = (j >= 0) & (j < n0)
    A = np.zeros((len(p), n0))
    A[np.nonzero(ok)[0], j[ok]] = v[ok]
    return (A / A.sum(1, keepdims=True)).astype(np.float32)


# ------------------------------------------------------------------------------------------------ dynamical diffraction
class CrystalModel:
    """Fourier coefficients of a crystal's potential, ready for scattering matrices in any orientation."""

    def __init__(self, st, kv, sigma, g_pot=22.0):
        self.st, self.lam, self.sigma = st, wavelength_nm(kv), sigma
        self.B = np.asarray(st.B) * 10.0                                   # rows: reciprocal vectors (1/nm)
        L = np.linalg.norm(np.asarray(st.A), axis=1) / 10.0                # nm
        self.r = r = [int(math.ceil(g_pot * l)) + 1 for l in L]
        h = np.stack(np.meshgrid(*[np.arange(-a, a + 1) for a in r], indexing="ij"), -1)
        g = np.linalg.norm(h @ self.B, axis=-1)
        V = np.zeros(g.shape, np.complex128)
        m = g <= g_pot
        # the structure factor is defined with exp(+2 pi i h.r); V(x) = sum V_g exp(+2 pi i g.x) needs its conjugate
        hk = h[m]
        V[m] = np.concatenate([np.conj(st.V_g(hk[a:a + 20000])) for a in range(0, len(hk), 20000)])
        self.V = V
        strong = np.abs(V) > 1e-3
        # kinematically forbidden beams are excited by multiple scattering: keep every g that is a sum of two allowed ones
        a = h[strong & (g < 9.0)]
        reach = strong.copy()
        rr = np.array(r)
        for d in a[np.argsort(np.linalg.norm(a @ self.B, axis=1))][:80]:
            q = a + d
            q = q[np.all(np.abs(q) <= rr, axis=1)] + rr
            reach[q[:, 0], q[:, 1], q[:, 2]] = True
        sel = m & reach
        self.hkl, self.G = h[sel], h[sel] @ self.B

    def zone_beams(self, E, k_max):
        """Zero-order Laue zone beams (hkl, g in the zone frame E, |g|) up to k_max and their coupling matrix (V)."""
        r = [int(math.ceil(k_max * np.linalg.norm(a) / 10)) + 1 for a in np.asarray(self.st.A)]
        h = np.stack(np.meshgrid(*[np.arange(-a, a + 1) for a in r], indexing="ij"), -1).reshape(-1, 3)
        g = h @ self.B @ E.T
        kp = np.hypot(g[:, 0], g[:, 1])
        m = (np.abs(g[:, 2]) < 1e-6) & (kp < k_max)
        h, g, kp = h[m], g[m], kp[m]
        o = np.argsort(kp, kind="stable")
        h, g, kp = h[o], g[o], kp[o]
        dh = (h[:, None] - h[None]).reshape(-1, 3)
        u, iv = np.unique(dh, axis=0, return_inverse=True)
        V = np.conj(np.concatenate([self.st.V_g(u[a:a + 20000]) for a in range(0, len(u), 20000)]))
        V = V[iv.reshape(-1)].reshape(len(h), -1)
        c = np.zeros(len(h), bool)                                          # beams coupled to the direct beam
        c[0] = True
        while True:
            c2 = c | (np.abs(V[:, c]).max(1) > 1e-4)
            if c2.sum() == c.sum():
                break
            c = c2
        return h[c], g[c], kp[c], V[np.ix_(c, c)]

    def potential(self, dh):
        r = self.r
        ok = np.all(np.abs(dh) <= np.array(r), axis=-1)
        out = np.zeros(dh.shape[:-1], complex)
        d = dh[ok]
        out[ok] = self.V[d[:, 0] + r[0], d[:, 1] + r[1], d[:, 2] + r[2]]
        return out

    def smatrix_table(self, R, dt, nt, tilt=(0.0, 0.0), g_max=16.0, s_max=2.5, k_pass=None, dz_loss=0.3, absorb=ABSORB):
        """Amplitudes (nt + 1, beams) at thicknesses k dt behind the entrance face, for a plane wave along z.
        R: crystal Cartesian -> beam frame; tilt: beam direction (rad). Beams beyond k_pass are damped, like the
        anti-aliasing aperture of a multislice with slices dz_loss. Returns (g (beams, 3) in the beam frame, table)."""
        Gb = self.G @ np.asarray(R).T
        s = -(Gb[:, 2] + 0.5 * self.lam * (Gb[:, 0] ** 2 + Gb[:, 1] ** 2)) + tilt[0] * Gb[:, 0] + tilt[1] * Gb[:, 1]
        kp = np.hypot(Gb[:, 0], Gb[:, 1])
        m = (kp < g_max) & (np.abs(s) < s_max)
        if k_pass is not None:                                             # damped beams: excited far off the Ewald sphere
            m = ((kp < k_pass) & (np.abs(s) < s_max)) | ((kp >= k_pass) & (kp < g_max) & (np.abs(s) < 1 / dz_loss))
        m |= np.all(self.hkl == 0, axis=1)
        h, g, s, kp = self.hkl[m], Gb[m], s[m], kp[m]
        o = np.argsort(kp, kind="stable")
        h, g, s, kp = h[o], g[o], s[o], kp[o]
        M = self.sigma * (1 + 1j * absorb) * self.potential(h[:, None, :] - h[None, :, :])
        dg = 2 * math.pi * s + 0j
        if k_pass is not None:
            dg[kp > k_pass] += 2j / dz_loss
        M[np.diag_indices(len(s))] += dg
        U = expm(1j * M * dt)
        b = np.zeros((nt + 1, len(s)), np.complex128)
        b[0, 0] = 1                                                        # kp sorted: beam 0 is g = 0
        for k in range(nt):
            b[k + 1] = U @ b[k]
        return g, b.astype(np.complex64)
