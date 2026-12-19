"""Incoherent HAADF patch model in the Si-centred frame: I = b + sum_i A_species P_sigma(r - r_i),
P_sigma = aberration-free probe intensity (100 kV, alpha mrad) convolved with a Gaussian of width sigma.
Atom amplitudes are free per species, so no Z-exponent assumption."""
import json, numpy as np
from scipy.special import j1
from scipy.optimize import least_squares
from ase.io import read
from vff import relax, Topology
LAM = 0.0370  # Å, 100 kV

def psf_profile(sigma, alpha=0.030, rmax=8.0, dr=0.01):
    """Radial profile of Airy^2 (*) Gauss(sigma), via 2D FFT on a fine grid."""
    n = 1024; h = 0.02; x = (np.arange(n) - n // 2) * h; X, Y = np.meshgrid(x, x, indexing="ij"); R = np.hypot(X, Y)
    k = 2 * np.pi * alpha / LAM; z = np.maximum(k * R, 1e-9); airy = (2 * j1(z) / z) ** 2
    g = np.exp(-R ** 2 / (2 * max(sigma, 1e-3) ** 2))
    c = np.real(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(airy)) * np.fft.fft2(np.fft.ifftshift(g))))
    c = np.fft.fftshift(c); c /= c.max()
    r = np.arange(0, rmax, dr); prof = np.interp(r, x[n // 2:], c[n // 2, n // 2:])
    return r, prof

class Patch:
    """Atom list (u, v, species) in the Si-centred frame, from a relaxed structure: Si at origin, C1 along +u."""
    def __init__(self, atoms, rmax=7.5):
        sym = np.array(atoms.get_chemical_symbols()); k = int(np.where(sym == "Si")[0][0]) if "Si" in sym else len(sym) // 2
        L = atoms.cell.diagonal()[:2]; d = (atoms.positions[:, :2] - atoms.positions[k, :2] + L / 2) % L - L / 2
        r = np.hypot(*d.T); nn = np.argsort(r)[1:4]; th = np.arctan2(d[nn, 1], d[nn, 0])
        phi = np.angle(np.exp(3j * th).mean()) / 3; c, s = np.cos(-phi), np.sin(-phi)
        d = d @ np.array([[c, s], [-s, c]])  # rotate by -phi
        keep = r < rmax; self.uv = d[keep]; self.si = sym[keep] == "Si"; self.r = r[keep]
        self.dproj = np.sort(r)[1:4].mean()

def render(patch, U, sigma, A_si, A_c, b, alpha=0.030, sigma_c=None):
    """sigma for the centre (Si) atom, sigma_c for all others (averaging adds relative-jitter blur to them)."""
    r, prof = psf_profile(sigma, alpha); rc, profc = psf_profile(sigma_c, alpha) if sigma_c else (r, prof)
    UU, VV = np.meshgrid(U, U, indexing="ij"); img = np.full(UU.shape, float(b))
    for (u, v), isSi in zip(patch.uv, patch.si):
        img += A_si * np.interp(np.hypot(UU - u, VV - v), r, prof, right=0) if isSi else A_c * np.interp(np.hypot(UU - u, VV - v), rc, profc, right=0)
    return img

def fit(patch, data, U, rfit=4.5, err=None, x0=(0.45, 0.25, 0.05, 0.08, 0.45), two_sigma=False):
    UU, VV = np.meshgrid(U, U, indexing="ij"); m = np.hypot(UU, VV) < rfit
    w = 1 / err[m] if err is not None else 1.0
    x0 = list(x0) if two_sigma else list(x0[:4])
    def res(q):
        return ((render(patch, U, q[0], q[1], q[2], q[3], sigma_c=q[4] if two_sigma else None)[m] - data[m]) * w)
    lb, ub = [0.05, 0, 0, -1, 0.05], [1.5, 10, 10, 1, 1.5]; n = len(x0)
    r = least_squares(res, x0, bounds=(lb[:n], ub[:n]), x_scale=[0.1, 0.1, 0.02, 0.02, 0.1][:n], diff_step=1e-3)
    return r.x, float((r.fun ** 2).sum()), int(m.sum())

def family(r0s, flat=False):
    """VFF Si_sub3 relaxations for a range of r0_SiC (C-C terms from MACE fit; other Si terms MACE-VFF)."""
    p = json.load(open("params_mace.json"))["mace_vff"]; base = read("models/Si_sub3.extxyz")
    k = base.get_chemical_symbols().index("Si"); s0 = base.copy(); s0.positions[:, 2] = np.median(base.positions[:, 2])
    if not flat: s0.positions[k, 2] += 0.4
    T = Topology(base); out = []
    for r0 in r0s:
        q = dict(p, r0_SiC=r0); a = relax(s0, q, T); s0 = a.copy() if not flat else s0
        out.append(a)
    return out
