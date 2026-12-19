"""Clean-room Challenge 2.4 TEM-column inversion policies and physics forward model.

This module has two roles:

1. Normal import by tests and evaluator tools to inspect the forward model, nominal pool, and diagnostics.
2. Standalone source text executed inside ``bubblewrap`` by the isolated column policy runner
   with only standard-library modules, ``numpy``, ``scipy``, and optional in-memory ``numba.njit`` (no
   disk caching, because ``<policy>`` has no file locator; pure-NumPy fallback is included, and zero internal
   harness packages, external simulator packages, or host paths are imported or queried).

All column predictions and prior-surrogate models derive strictly from public Titan 300 nominal geometry and
first-principles relativistic Glaser/multipole ray equations (paraxial Larmor design solver, 3rd-order chromatic
upstream polynomial map, and batched 3D RK4 downstream transport). No simulator code or hidden state is imported
or queried.
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Any

import numpy as np

try:
    from numba import njit as _numba_njit
except ImportError:  # pragma: no cover - numba is in POLICY_ALLOWED_PACKAGES
    _numba_njit = None

try:
    from scipy.linalg import cho_factor, cho_solve, solve_triangular
    from scipy.optimize import brentq
except ImportError:  # pragma: no cover - scipy is in POLICY_ALLOWED_PACKAGES
    cho_factor = None
    cho_solve = None
    solve_triangular = None
    brentq = None


# ---------------------------------------------------------------- public physical & Titan 300 constants
Q_E = 1.602176634e-19
M_E = 9.1093837015e-31
C_L = 299792458.0
H_PL = 6.62607015e-34
EPS = Q_E / (2.0 * M_E * C_L ** 2)
ETA = math.sqrt(Q_E / (2.0 * M_E))

BEAM_ENERGY_V = 300_000.0
START_POTENTIAL_V = 4_500.0
ENERGY_SPREAD_EV = 0.8
VIRTUAL_SOURCE_SIZE_M = 15.0e-9
C2_APERTURE_DIAMETER_M = 70.0e-6
SIG_S_M = VIRTUAL_SOURCE_SIZE_M / 2.3548
AP_Z_M = 0.65694
AP_RADIUS_M = 0.5 * C2_APERTURE_DIAMETER_M
SPEC_Z_M = 0.900
CAMERA_Z_M = 1.610
CAMERA_PX = 4096
BASE_PX_M = 14.0e-6
DEFAULT_BINNING = 8
DEFAULT_EXPOSURE_S = 0.01

GRATING_PERIOD_M = 463.0e-9
GRATING_BAR_FRACTION = 0.35
CRYSTAL_D_M = 0.2039e-9
CRYSTAL_SCATTER_FRACTION = 0.25
MIN_QUALITY_COUNTS = 100

ALL_LENSES: tuple[str, ...] = (
    'c1_lens',
    'c2_lens',
    'c3_lens',
    'mini_condenser',
    'objective_lens',
    'diffraction_lens',
    'intermediate_lens',
    'projector_lens_1',
    'projector_lens_2',
)

# Public nominal Titan 300 values preserved for module-level test compatibility; ColumnForwardModel always reads
# nominal_geometry directly and solves gun_V / peak fields dynamically from nominal_geometry.
B_NOM: dict[str, float] = {
    'c1_lens': 0.344899251385641,
    'c2_lens': 0.087025978984529,
    'c3_lens': 0.12,
    'mini_condenser': 0.08,
    'objective_lens': 3.704709550272928,
    'diffraction_lens': 0.425930898890751,
    'intermediate_lens': 0.407300285669414,
    'projector_lens_1': 0.423145912245807,
    'projector_lens_2': 0.262574971415871,
}
LENS_NOM_Z: dict[str, float] = {
    'c1_lens': 0.5378,
    'c2_lens': 0.6345,
    'c3_lens': 0.7349,
    'mini_condenser': 0.8709,
    'objective_lens': 0.9000,
    'diffraction_lens': 1.0613,
    'intermediate_lens': 1.1542,
    'projector_lens_1': 1.2000,
    'projector_lens_2': 1.2773,
}
LENS_NOM_A: dict[str, float] = {
    'c1_lens': 0.008,
    'c2_lens': 0.008,
    'c3_lens': 0.008,
    'mini_condenser': 0.0025,
    'objective_lens': 0.002,
    'diffraction_lens': 0.005,
    'intermediate_lens': 0.005,
    'projector_lens_1': 0.005,
    'projector_lens_2': 0.005,
}
DEFL_NOM_Z: dict[str, float] = {
    'image_deflector_upper': 0.9504,
    'image_deflector_lower': 0.9933,
}

# Downstream lenses whose 20*a Glaser tail intersects (Z_SPEC_M, Z_CAM_M) in L1
DOWNSTREAM_LENSES: tuple[str, ...] = (
    'mini_condenser',
    'objective_lens',
    'diffraction_lens',
    'intermediate_lens',
    'projector_lens_1',
    'projector_lens_2',
)
L1_LENSES: tuple[str, ...] = (
    'diffraction_lens',
    'intermediate_lens',
    'projector_lens_1',
    'projector_lens_2',
)
L1_DEFLECTORS: tuple[str, ...] = ('image_deflector_upper', 'image_deflector_lower')

L1_PARAMS: tuple[tuple[str, str], ...] = (
    ('diffraction_lens', 'z_mm'),
    ('diffraction_lens', 'half_width_mm'),
    ('diffraction_lens', 'gain'),
    ('intermediate_lens', 'z_mm'),
    ('intermediate_lens', 'half_width_mm'),
    ('intermediate_lens', 'gain'),
    ('projector_lens_1', 'z_mm'),
    ('projector_lens_1', 'half_width_mm'),
    ('projector_lens_1', 'gain'),
    ('projector_lens_2', 'z_mm'),
    ('projector_lens_2', 'half_width_mm'),
    ('projector_lens_2', 'gain'),
    ('image_deflector_upper', 'z_mm'),
    ('image_deflector_upper', 'gain_mT_per_unit'),
    ('image_deflector_upper', 'rotation_deg'),
    ('image_deflector_lower', 'z_mm'),
    ('image_deflector_lower', 'gain_mT_per_unit'),
    ('image_deflector_lower', 'rotation_deg'),
)
AXIAL_Z_INDICES = (0, 3, 6, 9, 12, 15)
NUISANCE_INDICES = tuple(i for i in range(len(L1_PARAMS)) if i not in AXIAL_Z_INDICES)

OBS_NAMES: tuple[str, ...] = (
    'rho0', 'dcx', 'dcy', 'rhoS', 'b4_re', 'b4_im',
    'sUx', 'sUy', 'rhoU', 'sLx', 'sLy', 'rhoL',
)
N_OBS = len(OBS_NAMES)
HT_STRATA = (-20.0, 0.0, 20.0)
WARMUP_INDICES = (0, 1, 2, 3)
POOL_SIZE = 64
BUDGET_BLOCKS = 28
X_CLIP = 2.5


def _make_post_z_nodes(z_end: float = 1.425) -> np.ndarray:
    """Smooth piecewise-uniform post-specimen z-grid through all downstream lens/deflector tails."""
    z_cap = min(CAMERA_Z_M, max(float(z_end), 1.425))
    return np.ascontiguousarray(np.concatenate([
        np.linspace(SPEC_Z_M, 0.915, 50, endpoint=False),     # 0.30 mm across 3.705 T objective_lens peak
        np.linspace(0.915, 0.942, 45, endpoint=False),        # 0.60 mm across objective tail
        np.linspace(0.942, 1.022, 95, endpoint=False),        # 0.84 mm across both image deflectors
        np.linspace(1.022, z_cap, max(200, int(math.ceil((z_cap - 1.022) / 0.0014)))),
    ]), dtype=np.float64)


Z_GRID = _make_post_z_nodes(1.425)

# Deflector stencil kept for test-level 3D comparison compatibility
_R_RING = math.sqrt(2.0 / 3.0)
_ANGS4 = np.array([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], dtype=float)
_U5_D = np.vstack([[0.0, 0.0], np.column_stack([_R_RING * np.cos(_ANGS4), _R_RING * np.sin(_ANGS4)])])
_W5_D = np.array([0.25] + [0.1875] * 4, dtype=float)


def electron_wavelength(phi: float) -> float:
    """Relativistic de Broglie wavelength [m] at kinetic potential ``phi`` [V]."""
    return H_PL / math.sqrt(2.0 * M_E * Q_E * phi * (1.0 + EPS * phi))


def _njit_or_py(fn):
    """Compile with in-memory Numba ``@njit`` when available (no disk caching inside bwrap)."""
    if _numba_njit is not None:
        return _numba_njit(error_model='numpy')(fn)
    return fn


# ---------------------------------------------------------------- paraxial & 3D upstream kernels
@_njit_or_py
def _axial_u_derivs(z: float, phi0: float, steps: np.ndarray) -> tuple[float, float, float, float, float]:
    """Axial electrostatic potential U(z) and derivatives U', U'', U''', U^(4)."""
    u0, u1, u2, u3, u4 = phi0, 0.0, 0.0, 0.0, 0.0
    for k in range(steps.shape[0]):
        d = steps[k, 1]
        u = (z - steps[k, 0]) / d
        du = steps[k, 2]
        if u >= 10.0:
            u0 += du
        elif u > -10.0:
            t = math.tanh(u)
            s2 = 1.0 - t * t
            u0 += du * 0.5 * (1.0 + t)
            u1 += du * 0.5 * s2 / d
            u2 += du * (-t * s2) / (d * d)
            u3 += du * s2 * (3.0 * t * t - 1.0) / (d * d * d)
            u4 += du * 4.0 * t * s2 * (2.0 - 3.0 * t * t) / (d * d * d * d)
    return u0, u1, u2, u3, u4


@_njit_or_py
def _axial_b_glaser(z: float, lens_z: np.ndarray, lens_a: np.ndarray, lens_B: np.ndarray) -> float:
    """Axial Glaser bell magnetic field B(z) for fixed nominal design solve."""
    b = 0.0
    gk = 1.0 / 401.0
    inv = 401.0 / 400.0
    for i in range(lens_z.shape[0]):
        b0 = lens_B[i]
        if b0 == 0.0:
            continue
        a = lens_a[i]
        s = z - lens_z[i]
        if abs(s) >= 20.0 * a:
            continue
        a2 = a * a
        b += (b0 * inv) * (a2 / (a2 + s * s) - gk)
    return b


@_njit_or_py
def _par_rhs(z: float, r: float, rp: float, dE: float,
             lens_z: np.ndarray, lens_a: np.ndarray, lens_B: np.ndarray,
             phi0: float, steps: np.ndarray) -> float:
    u0, u1, u2, _, _ = _axial_u_derivs(z, phi0, steps)
    u = u0 + dE
    b = _axial_b_glaser(z, lens_z, lens_a, lens_B)
    ph = u * (1.0 + EPS * u)
    gs = 1.0 + 2.0 * EPS * u
    return -gs * u1 / (2.0 * ph) * rp - (gs * u2 / (4.0 * ph) + ETA * ETA * b * b / (4.0 * ph)) * r


@_njit_or_py
def _paraxial_integrate(r0: float, rp0: float, z0: float, z1: float, dE: float,
                        lens_z: np.ndarray, lens_a: np.ndarray, lens_B: np.ndarray,
                        phi0: float, steps: np.ndarray, intervals: np.ndarray) -> tuple[float, float]:
    """Adaptive step-scheduled RK4 paraxial trajectory integrator."""
    r = r0
    rp = rp0
    z = z0
    while z < z1 - 1e-15:
        h0 = 1e30
        nxt = z1
        for k in range(intervals.shape[0]):
            if intervals[k, 0] <= z < intervals[k, 1]:
                if intervals[k, 2] < h0:
                    h0 = intervals[k, 2]
                if intervals[k, 1] < nxt:
                    nxt = intervals[k, 1]
            elif z < intervals[k, 0] < nxt:
                nxt = intervals[k, 0]
        if h0 > 1e29:
            r += rp * (nxt - z)
            z = nxt
        else:
            n = int(math.ceil((nxt - z) / h0 - 1e-9))
            if n < 1:
                n = 1
            h = (nxt - z) / n
            hm = 0.5 * h
            h6 = h / 6.0
            for _ in range(n):
                k1r = rp
                k1v = _par_rhs(z, r, rp, dE, lens_z, lens_a, lens_B, phi0, steps)
                k2r = rp + hm * k1v
                k2v = _par_rhs(z + hm, r + hm * k1r, rp + hm * k1v, dE, lens_z, lens_a, lens_B, phi0, steps)
                k3r = rp + hm * k2v
                k3v = _par_rhs(z + hm, r + hm * k2r, rp + hm * k2v, dE, lens_z, lens_a, lens_B, phi0, steps)
                k4r = rp + h * k3v
                k4v = _par_rhs(z + h, r + h * k3r, rp + h * k3v, dE, lens_z, lens_a, lens_B, phi0, steps)
                r += h6 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
                rp += h6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
                z += h
            z = nxt
    return r, rp


@_njit_or_py
def _deriv_upstream(z: float, x: float, y: float, xp: float, yp: float, dE: float,
                    lens_z: np.ndarray, lens_a: np.ndarray, lens_B: np.ndarray,
                    phi0: float, steps: np.ndarray) -> tuple[float, float]:
    r2 = x * x + y * y
    bx, by, bz = 0.0, 0.0, 0.0
    gk = 1.0 / 401.0
    inv = 401.0 / 400.0
    for i in range(lens_z.shape[0]):
        b0 = lens_B[i]
        if b0 == 0.0:
            continue
        a = lens_a[i]
        s = z - lens_z[i]
        if abs(s) >= 20.0 * a:
            continue
        a2 = a * a
        d1 = a2 + s * s
        d2 = d1 * d1
        d3 = d2 * d1
        d4 = d2 * d2
        b1 = -2.0 * a2 * s / d2
        b2 = a2 * (6.0 * s * s - 2.0 * a2) / d3
        b3 = 24.0 * a2 * s * (a2 - s * s) / d4
        bn = b0 * inv
        bz += bn * (a2 / d1 - gk - 0.25 * r2 * b2)
        br = bn * (-0.5 * b1 + r2 * b3 * 0.0625)
        bx += x * br
        by += y * br
    u0, u1, u2, u3, u4 = _axial_u_derivs(z, phi0, steps)
    phi = u0 - 0.25 * r2 * u2 + r2 * r2 * u4 * 0.015625 + dE
    if phi <= 0.0:
        phi = 1e-6
    gr = -0.5 * u2 + r2 * u4 * 0.0625
    px_f, py_f, pz_f = x * gr, y * gr, u1 - 0.25 * r2 * u3
    ph = phi * (1.0 + EPS * phi)
    gs = 1.0 + 2.0 * EPS * phi
    rho2 = 1.0 + xp * xp + yp * yp
    rho = math.sqrt(rho2)
    ce = rho2 / (2.0 * ph) * gs
    cm = ETA * rho / math.sqrt(ph)
    xpp = ce * (px_f - xp * pz_f) + cm * ((1.0 + xp * xp) * by - yp * bz - xp * yp * bx)
    ypp = ce * (py_f - yp * pz_f) + cm * (-(1.0 + yp * yp) * bx + xp * bz + xp * yp * by)
    return xpp, ypp


@_njit_or_py
def _trace_upstream_rk4(states: np.ndarray, dE_arr: np.ndarray, z0: float, z1: float,
                        lens_z: np.ndarray, lens_a: np.ndarray, lens_B: np.ndarray,
                        phi0: float, steps: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    """3D relativistic RK4 trace from source through electrostatic gun/accelerator + condensers."""
    n_rays = states.shape[0]
    out = np.empty((n_rays, 4), dtype=np.float64)
    for n in range(n_rays):
        x, y, xp, yp = states[n, 0], states[n, 1], states[n, 2], states[n, 3]
        dE = dE_arr[n]
        z = z0
        ok = True
        while ok and z < z1 - 1e-15:
            h0 = 1e30
            nxt = z1
            for k in range(intervals.shape[0]):
                if intervals[k, 0] <= z < intervals[k, 1]:
                    if intervals[k, 2] < h0:
                        h0 = intervals[k, 2]
                    if intervals[k, 1] < nxt:
                        nxt = intervals[k, 1]
                elif z < intervals[k, 0] < nxt:
                    nxt = intervals[k, 0]
            if h0 > 1e29:
                dz = nxt - z
                x += xp * dz
                y += yp * dz
                z = nxt
            else:
                nst = int(math.ceil((nxt - z) / h0 - 1e-9))
                if nst < 1:
                    nst = 1
                h = (nxt - z) / nst
                hm = 0.5 * h
                h6 = h / 6.0
                for _ in range(nst):
                    a1, b1 = _deriv_upstream(z, x, y, xp, yp, dE, lens_z, lens_a, lens_B, phi0, steps)
                    x2, y2, xp2, yp2 = x + hm * xp, y + hm * yp, xp + hm * a1, yp + hm * b1
                    a2, b2 = _deriv_upstream(z + hm, x2, y2, xp2, yp2, dE, lens_z, lens_a, lens_B, phi0, steps)
                    x3, y3, xp3, yp3 = x + hm * xp2, y + hm * yp2, xp + hm * a2, yp + hm * b2
                    a3, b3 = _deriv_upstream(z + hm, x3, y3, xp3, yp3, dE, lens_z, lens_a, lens_B, phi0, steps)
                    x4, y4, xp4, yp4 = x + h * xp3, y + h * yp3, xp + h * a3, yp + h * b3
                    a4, b4 = _deriv_upstream(z + h, x4, y4, xp4, yp4, dE, lens_z, lens_a, lens_B, phi0, steps)
                    x += h6 * (xp + 2.0 * xp2 + 2.0 * xp3 + xp4)
                    y += h6 * (yp + 2.0 * yp2 + 2.0 * yp3 + yp4)
                    xp += h6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
                    yp += h6 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
                    z += h
                z = nxt
            if not (abs(x) < 1.0 and abs(y) < 1.0 and abs(xp) < 10.0 and abs(yp) < 10.0):
                ok = False
        if ok:
            out[n, 0], out[n, 1], out[n, 2], out[n, 3] = x, y, xp, yp
        else:
            out[n, 0], out[n, 1], out[n, 2], out[n, 3] = np.nan, np.nan, np.nan, np.nan
    return out


# ---------------------------------------------------------------- downstream 3D RK4 + C^1 Glaser taper kernels
def _trace_rays_numpy(
    z_grid: np.ndarray, lz: np.ndarray, la: np.ndarray, lb: np.ndarray,
    dz_u: np.ndarray, dBx_u: np.ndarray, dBy_u: np.ndarray,
    dz_l: np.ndarray, dBx_l: np.ndarray, dBy_l: np.ndarray,
    phi: np.ndarray, states: np.ndarray, mode_flags: np.ndarray, z_cam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy batched 3D RK4 downstream propagator for ``(n_batch, n_rays)`` trajectories.

    ``mode_flags[r]``: ``0`` = undriven (Frame 0 & Frame S), ``1`` = upper deflector driven, ``2`` = lower driven.
    """
    n_batch, n_rays, _ = states.shape
    cm0 = ETA / np.sqrt(phi * (1.0 + EPS * phi))
    gk = 1.0 / 401.0
    bn = lb / (1.0 - gk)
    a2 = la * la
    cutoff = 20.0 * la
    m_u = (mode_flags == 1)[None, :]
    m_l = (mode_flags == 2)[None, :]

    x = states[:, :, 0].copy()
    y = states[:, :, 1].copy()
    xp = states[:, :, 2].copy()
    yp = states[:, :, 3].copy()
    z1u, z2u = dz_u - 0.005, dz_u + 0.005
    z1l, z2l = dz_l - 0.005, dz_l + 0.005
    cm0_r = cm0[:, None]

    def deriv3(z: float, xx: np.ndarray, yy: np.ndarray,
               xxp: np.ndarray, yyp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r2v = xx * xx + yy * yy
        bz = np.zeros_like(xx)
        br = np.zeros_like(xx)
        for l_idx in range(lz.shape[1]):
            s = z - lz[:, l_idx:l_idx + 1]
            abs_s = np.abs(s)
            cut_l = cutoff[:, l_idx:l_idx + 1]
            mask = abs_s < cut_l
            if not np.any(mask):
                continue
            al2 = a2[:, l_idx:l_idx + 1]
            t_lo = 0.975 * cut_l
            u = np.clip((cut_l - abs_s) / np.maximum(cut_l - t_lo, 1e-15), 0.0, 1.0)
            taper = u * u * (3.0 - 2.0 * u)
            bn_m = np.where(mask, bn[:, l_idx:l_idx + 1] * taper, 0.0)
            inv_d = 1.0 / (al2 + s * s)
            inv_d2 = inv_d * inv_d
            b1 = -2.0 * al2 * s * inv_d2
            b2 = al2 * (6.0 * s * s - 2.0 * al2) * inv_d2 * inv_d
            b3 = 24.0 * al2 * s * (al2 - s * s) * inv_d2 * inv_d2
            bz += bn_m * (al2 * inv_d - gk - 0.25 * r2v * b2)
            br += bn_m * (-0.5 * b1 + r2v * b3 * 0.0625)
        bx = xx * br
        by = yy * br
        mask_u = (z >= z1u - 0.016) & (z <= z2u + 0.016)
        if np.any(mask_u):
            gu = np.where(mask_u, 0.5 * (np.tanh((z - z1u) / 0.002) - np.tanh((z - z2u) / 0.002)), 0.0)[:, None]
            bx = np.where(m_u, bx + dBx_u[:, None] * gu, bx)
            by = np.where(m_u, by + dBy_u[:, None] * gu, by)
        mask_l = (z >= z1l - 0.016) & (z <= z2l + 0.016)
        if np.any(mask_l):
            gl = np.where(mask_l, 0.5 * (np.tanh((z - z1l) / 0.002) - np.tanh((z - z2l) / 0.002)), 0.0)[:, None]
            bx = np.where(m_l, bx + dBx_l[:, None] * gl, bx)
            by = np.where(m_l, by + dBy_l[:, None] * gl, by)
        cm = cm0_r * np.sqrt(1.0 + xxp * xxp + yyp * yyp)
        return (
            cm * ((1.0 + xxp * xxp) * by - yyp * bz - xxp * yyp * bx),
            cm * (-(1.0 + yyp * yyp) * bx + xxp * bz + xxp * yyp * by),
        )

    alive = np.ones((n_batch, n_rays), dtype=bool)
    for k in range(len(z_grid) - 1):
        z = float(z_grid[k])
        h = float(z_grid[k + 1] - z_grid[k])
        zm, zb = z + 0.5 * h, z + h
        a1, b1 = deriv3(z, x, y, xp, yp)
        x2, y2, xp2, yp2 = x + 0.5 * h * xp, y + 0.5 * h * yp, xp + 0.5 * h * a1, yp + 0.5 * h * b1
        a2k, b2k = deriv3(zm, x2, y2, xp2, yp2)
        x3, y3, xp3, yp3 = x + 0.5 * h * xp2, y + 0.5 * h * yp2, xp + 0.5 * h * a2k, yp + 0.5 * h * b2k
        a3, b3 = deriv3(zm, x3, y3, xp3, yp3)
        x4, y4, xp4, yp4 = x + h * xp3, y + h * yp3, xp + h * a3, yp + h * b3
        a4, b4 = deriv3(zb, x4, y4, xp4, yp4)
        x += (h / 6.0) * (xp + 2.0 * xp2 + 2.0 * xp3 + xp4)
        y += (h / 6.0) * (yp + 2.0 * yp2 + 2.0 * yp3 + yp4)
        xp += (h / 6.0) * (a1 + 2.0 * a2k + 2.0 * a3 + a4)
        yp += (h / 6.0) * (b1 + 2.0 * b2k + 2.0 * b3 + b4)
        alive &= (np.abs(x) < 1.0) & (np.abs(y) < 1.0) & (np.abs(xp) < 10.0) & (np.abs(yp) < 10.0)
        x = np.where(alive, x, 0.0)
        y = np.where(alive, y, 0.0)
        xp = np.where(alive, xp, 0.0)
        yp = np.where(alive, yp, 0.0)

    dz_cam = z_cam - float(z_grid[-1])
    x = np.where(alive, x + xp * dz_cam, np.nan)
    y = np.where(alive, y + yp * dz_cam, np.nan)
    return x, y, alive


if _numba_njit is not None:
    @_numba_njit(error_model='numpy')
    def _trace_rays_numba(
        z_grid: np.ndarray, lz: np.ndarray, la: np.ndarray, lb: np.ndarray,
        dz_u: np.ndarray, dBx_u: np.ndarray, dBy_u: np.ndarray,
        dz_l: np.ndarray, dBx_l: np.ndarray, dBy_l: np.ndarray,
        phi: np.ndarray, states: np.ndarray, mode_flags: np.ndarray, z_cam: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """In-memory Numba batched 3D RK4 downstream propagator with C^1 Glaser tail taper."""
        n_batch, n_rays, _ = states.shape
        n_lenses = lz.shape[1]
        gk = 1.0 / 401.0
        inv_1mgk = 1.0 / (1.0 - gk)
        x_out = np.empty((n_batch, n_rays), dtype=np.float64)
        y_out = np.empty((n_batch, n_rays), dtype=np.float64)
        alive_out = np.ones((n_batch, n_rays), dtype=np.bool_)
        a2 = la * la
        bn = lb * inv_1mgk
        cut = 20.0 * la
        n_steps = len(z_grid) - 1
        dz_cam = z_cam - z_grid[n_steps]

        for b in range(n_batch):
            ph = phi[b]
            cm0 = ETA / math.sqrt(ph * (1.0 + EPS * ph))
            z1u, z2u = dz_u[b] - 0.005, dz_u[b] + 0.005
            z1l, z2l = dz_l[b] - 0.005, dz_l[b] + 0.005
            dbx_u, dby_u = dBx_u[b], dBy_u[b]
            dbx_l, dby_l = dBx_l[b], dBy_l[b]

            for r in range(n_rays):
                xx = states[b, r, 0]
                yy = states[b, r, 1]
                xp = states[b, r, 2]
                yp = states[b, r, 3]
                md = mode_flags[r]
                alive = True

                for k in range(n_steps):
                    if not alive:
                        break
                    za = z_grid[k]
                    zb = z_grid[k + 1]
                    h = zb - za
                    zm = za + 0.5 * h
                    x0, y0, xp0, yp0 = xx, yy, xp, yp
                    a1, b1, a2s, b2s, a3, b3, a4, b4 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                    xps2, yps2, xps3, yps3, xps, yps = xp0, yp0, xp0, yp0, xp0, yp0
                    for stg in range(4):
                        if stg == 0:
                            zc, xs, ys, xps, yps = za, x0, y0, xp0, yp0
                        elif stg == 1:
                            zc, xs, ys, xps, yps = zm, x0 + 0.5 * h * xp0, y0 + 0.5 * h * yp0, xps2, yps2
                        elif stg == 2:
                            zc, xs, ys, xps, yps = zm, x0 + 0.5 * h * xps2, y0 + 0.5 * h * yps2, xps3, yps3
                        else:
                            zc, xs, ys, xps, yps = zb, x0 + h * xps3, y0 + h * yps3, xp0 + h * a3, yp0 + h * b3
                        r2v = xs * xs + ys * ys
                        bz_r, br_r = 0.0, 0.0
                        for l_idx in range(n_lenses):
                            s = zc - lz[b, l_idx]
                            as_v = abs(s)
                            c_l = cut[b, l_idx]
                            if as_v < c_l:
                                al2 = a2[b, l_idx]
                                inv_d = 1.0 / (al2 + s * s)
                                inv_d2 = inv_d * inv_d
                                t_lo = 0.975 * c_l
                                tap = 1.0
                                if as_v > t_lo:
                                    u = (c_l - as_v) / max(c_l - t_lo, 1e-15)
                                    tap = u * u * (3.0 - 2.0 * u)
                                bnl = bn[b, l_idx] * tap
                                b1_l = -2.0 * al2 * s * inv_d2
                                b2_l = al2 * (6.0 * s * s - 2.0 * al2) * inv_d2 * inv_d
                                b3_l = 24.0 * al2 * s * (al2 - s * s) * inv_d2 * inv_d2
                                bz_r += bnl * (al2 * inv_d - gk - 0.25 * r2v * b2_l)
                                br_r += bnl * (-0.5 * b1_l + r2v * b3_l * 0.0625)
                        bx_r, by_r = xs * br_r, ys * br_r
                        if md == 1 and z1u - 0.016 <= zc <= z2u + 0.016:
                            gu = 0.5 * (math.tanh((zc - z1u) / 0.002) - math.tanh((zc - z2u) / 0.002))
                            bx_r += dbx_u * gu
                            by_r += dby_u * gu
                        elif md == 2 and z1l - 0.016 <= zc <= z2l + 0.016:
                            gl = 0.5 * (math.tanh((zc - z1l) / 0.002) - math.tanh((zc - z2l) / 0.002))
                            bx_r += dbx_l * gl
                            by_r += dby_l * gl
                        cm = cm0 * math.sqrt(1.0 + xps * xps + yps * yps)
                        ax = cm * ((1.0 + xps * xps) * by_r - yps * bz_r - xps * yps * bx_r)
                        ay = cm * (-(1.0 + yps * yps) * bx_r + xps * bz_r + xps * yps * by_r)
                        if stg == 0:
                            a1, b1 = ax, ay
                            xps2, yps2 = xp0 + 0.5 * h * a1, yp0 + 0.5 * h * b1
                        elif stg == 1:
                            a2s, b2s = ax, ay
                            xps3, yps3 = xp0 + 0.5 * h * a2s, yp0 + 0.5 * h * b2s
                        elif stg == 2:
                            a3, b3 = ax, ay
                        else:
                            a4, b4 = ax, ay
                    nx = x0 + (h / 6.0) * (xp0 + 2.0 * xps2 + 2.0 * xps3 + xps)
                    ny = y0 + (h / 6.0) * (yp0 + 2.0 * yps2 + 2.0 * yps3 + yps)
                    nxp = xp0 + (h / 6.0) * (a1 + 2.0 * a2s + 2.0 * a3 + a4)
                    nyp = yp0 + (h / 6.0) * (b1 + 2.0 * b2s + 2.0 * b3 + b4)
                    if not (abs(nx) < 1.0 and abs(ny) < 1.0 and abs(nxp) < 10.0 and abs(nyp) < 10.0):
                        alive = False
                    else:
                        xx, yy, xp, yp = nx, ny, nxp, nyp

                alive_out[b, r] = alive
                if alive:
                    x_out[b, r] = xx + xp * dz_cam
                    y_out[b, r] = yy + yp * dz_cam
                else:
                    x_out[b, r] = np.nan
                    y_out[b, r] = np.nan
        return x_out, y_out, alive_out
else:
    _trace_rays_numba = None


# ---------------------------------------------------------------- forward model & nominal solver
def _monomials(nvar: int, deg: int) -> list[tuple[int, ...]]:
    return [e for e in itertools.product(range(deg + 1), repeat=nvar) if sum(e) <= deg]


def _poly_features(x_mat: np.ndarray, dEs: np.ndarray, exps: list[tuple[int, ...]]) -> np.ndarray:
    deg = max(sum(e) for e in exps)
    pw = [[np.ones(x_mat.shape[0], dtype=np.float64)] for _ in range(x_mat.shape[1])]
    for k in range(x_mat.shape[1]):
        for _ in range(deg):
            pw[k].append(pw[k][-1] * x_mat[:, k])
    feat = np.empty((x_mat.shape[0], len(exps)), dtype=np.float64)
    for j, e in enumerate(exps):
        v = pw[0][e[0]]
        for k in range(1, len(e)):
            if e[k]:
                v = v * pw[k][e[k]]
        feat[:, j] = v
    return np.hstack([feat, dEs[:, None] * np.hstack([np.ones((len(dEs), 1), dtype=np.float64), x_mat])])


def _moments_from_xy(xs: np.ndarray, ys: np.ndarray, w: np.ndarray, px2_12: float,
                     need_b4: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized weighted (cx, cy, rho, b4_re, b4_im) over ``(B, R)`` ray landing arrays."""
    cx = xs @ w
    cy = ys @ w
    dx = xs - cx[:, None]
    dy = ys - cy[:, None]
    dx2 = dx * dx
    dy2 = dy * dy
    vsum = (dx2 + dy2) @ w
    rho = np.sqrt(np.maximum(0.5 * vsum, 0.0) + px2_12)
    if not need_b4:
        z0 = np.zeros_like(rho)
        return cx, cy, rho, z0, z0
    q4_re = (dx2 * dx2 - 6.0 * dx2 * dy2 + dy2 * dy2) @ w
    q4_im = (4.0 * dx2 * dx * dy - 4.0 * dx * dy2 * dy) @ w
    denom = np.maximum(rho * rho * rho, 1e-12)
    return cx, cy, rho, q4_re / denom, q4_im / denom


class ColumnForwardModel:
    """Clean-room Titan 300 3D RK4 forward model initialized dynamically from public ``nominal_geometry``."""

    def __init__(self, nominal_geometry: dict[str, dict[str, float]],
                 parameter_scales: dict[str, dict[str, float]],
                 px: float = BASE_PX_M * DEFAULT_BINNING) -> None:
        self.nominal_geometry = nominal_geometry
        self.parameter_scales = parameter_scales
        self.px = float(px)

        self.lz_all = np.array([float(nominal_geometry[n]['z_mm']) * 1e-3 for n in ALL_LENSES], dtype=np.float64)
        self.la_all = np.array([float(nominal_geometry[n]['half_width_mm']) * 1e-3 for n in ALL_LENSES],
                               dtype=np.float64)
        self.c2_ap_z = float(nominal_geometry['c2_aperture']['z_mm']) * 1e-3
        self.nom_dz2 = np.array([float(nominal_geometry[n]['z_mm']) * 1e-3 for n in L1_DEFLECTORS], dtype=np.float64)
        self.nom_dg2 = np.array([float(nominal_geometry[n]['gain_mT_per_unit']) for n in L1_DEFLECTORS],
                                dtype=np.float64)

        self.p0 = np.array([self._nominal_scalar(nominal_geometry, el, par) for el, par in L1_PARAMS], dtype=np.float64)
        self.sp = np.array([float(parameter_scales[el][par]) for el, par in L1_PARAMS], dtype=np.float64)

        self.gun_V, self.lB_all, self.steps, self.ivs_up = self._solve_nominal_design()
        self.b_nom_map = {name: float(val) for name, val in zip(ALL_LENSES, self.lB_all)}

        idx_map = {n: i for i, n in enumerate(ALL_LENSES)}
        self._down_idx = [idx_map[n] for n in DOWNSTREAM_LENSES]
        self.nom_lz6 = np.ascontiguousarray(self.lz_all[self._down_idx], dtype=np.float64)
        self.nom_la6 = np.ascontiguousarray(self.la_all[self._down_idx], dtype=np.float64)
        self.nom_lB6 = np.ascontiguousarray(self.lB_all[self._down_idx], dtype=np.float64)
        # Headroom for +2.5 sigma shift (+5 mm) and +37.5% half-width on P2
        max_z_end = float(self.nom_lz6[-1] + 0.006 + 20.0 * self.nom_la6[-1] * 1.40)
        self.z_nodes = _make_post_z_nodes(max_z_end)

        self.quads = self._build_upstream_quadratures()
        self.spec_stats = {
            dEv: {
                'Q_out': q[0], 'w_out': q[1],
                'Q_in': q[2], 'w_in': q[3],
                'T_m': q[4],
                'Q_in_coarse': q[5], 'w_in_coarse': q[6],
            }
            for dEv, q in self.quads.items()
        }

    @staticmethod
    def _nominal_scalar(nominal_geometry: dict[str, dict[str, float]], element: str, param: str) -> float:
        if param in ('z_mm', 'half_width_mm', 'gain_mT_per_unit'):
            return float(nominal_geometry[element][param])
        if param == 'gain':
            return 1.0
        if param == 'rotation_deg':
            return 0.0
        raise KeyError(f'unknown L1 nominal scalar {element}.{param}')

    def _solve_nominal_design(self) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Solve public relativistic paraxial Larmor focus targets from ``nominal_geometry``."""
        lz, la = self.lz_all, self.la_all
        lB = np.array([0.2772872795, 0.1013360026, 0.12, 0.08, 1.837262641,
                       0.1919322912, 0.3083615231, 0.3083834538, 0.2857760634], dtype=np.float64)
        gun_V = -2366.968821

        def make_steps(v_gun: float) -> np.ndarray:
            st = [[0.032, 0.0015, v_gun], [0.038, 0.0015, -v_gun]]
            for p in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
                st.append([0.150 + p, 0.008, 49250.0])
            return np.array(st, dtype=np.float64)

        def make_intervals(step_factor: float) -> np.ndarray:
            ivs = [[0.032 - 0.015, 0.038 + 0.015, 0.25 * 0.0015 * step_factor]]
            for p in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
                zc = 0.150 + p
                ivs.append([zc - 0.08, zc + 0.08, 0.25 * 0.008 * step_factor])
            for zc, a in zip(lz, la):
                ivs.append([zc - 20.0 * a, zc + 20.0 * a, 0.25 * a * step_factor])
            return np.array(ivs, dtype=np.float64)

        ivs_par = make_intervals(0.2)
        steps = make_steps(gun_V)
        ph300 = BEAM_ENERGY_V * (1.0 + EPS * BEAM_ENERGY_V)

        def bmax(a: float) -> float:
            return math.sqrt(24.0 * ph300) / (ETA * a)

        def bisect_fallback(fn, a_lo: float, a_hi: float, tol: float) -> float:
            fa = fn(a_lo)
            for _ in range(100):
                mid = 0.5 * (a_lo + a_hi)
                fm = fn(mid)
                if fm == 0.0 or abs(a_hi - a_lo) <= tol:
                    return mid
                if (fa < 0.0 < fm) or (fa > 0.0 > fm):
                    a_hi = mid
                else:
                    a_lo, fa = mid, fm
            return 0.5 * (a_lo + a_hi)

        specs = (
            ('gun', -1, 'focus', 0.0, 0.110, -1.0, -4000.0),
            ('lens', 0, 'focus', 0.0, 0.5528, 1e-6, bmax(float(la[0]))),
            ('lens', 1, 'parallel', 0.0, SPEC_Z_M, 1e-6, bmax(float(la[1]))),
            ('lens', 4, 'focus', SPEC_Z_M, 1.04013, 0.5, 4.0),
            ('lens', 5, 'focus', SPEC_Z_M, 1.10775, 1e-6, bmax(float(la[5]))),
            ('lens', 6, 'focus', SPEC_Z_M, 1.1771, 1e-6, bmax(float(la[6]))),
            ('lens', 7, 'focus', SPEC_Z_M, 1.23865, 1e-6, bmax(float(la[7]))),
            ('lens', 8, 'focus', SPEC_Z_M, CAMERA_Z_M, 1e-6, bmax(float(la[8]))),
        )
        for _ in range(3):
            old_vals = [gun_V] + list(lB)
            for kind, idx, mode, z0, zt, lo, hi in specs:
                def f(val: float, kind=kind, idx=idx, mode=mode, z0=z0, zt=zt) -> float:
                    if kind == 'gun':
                        st = make_steps(val)
                        r, rp = _paraxial_integrate(0.0, 1.0, z0, zt, 0.0, lz, la, lB, START_POTENTIAL_V, st, ivs_par)
                    else:
                        lB[idx] = val
                        r, rp = _paraxial_integrate(0.0, 1.0, z0, zt, 0.0, lz, la, lB, START_POTENTIAL_V, steps, ivs_par)
                    return float(rp if mode == 'parallel' else r)

                grid = np.geomspace(abs(lo), abs(hi), 80) * np.sign(hi) if lo * hi > 0 else np.linspace(lo, hi, 80)
                prev = None
                root = None
                for p in grid:
                    pf = float(p)
                    v = f(pf)
                    if prev is not None and (v * prev[1] <= 0.0) and math.isfinite(v) and math.isfinite(prev[1]):
                        xt = 1e-14 * max(abs(pf), 1e-12)
                        if brentq is not None:
                            root = float(brentq(f, prev[0], pf, xtol=xt, rtol=1e-12, maxiter=200))
                        else:
                            root = float(bisect_fallback(f, prev[0], pf, xt))
                        break
                    prev = (pf, v)
                if root is None:
                    raise RuntimeError(f'nominal design solve failed for {kind}:{idx}')
                if kind == 'gun':
                    gun_V = root
                    steps = make_steps(gun_V)
                else:
                    lB[idx] = root
            cur_vals = [gun_V] + list(lB)
            if max(abs(a - b) / max(abs(b), 1e-30) for a, b in zip(cur_vals, old_vals)) < 1e-10:
                break
        return gun_V, lB, steps, make_intervals(0.45)

    def _build_upstream_quadratures(self) -> dict[float, tuple[np.ndarray, ...]]:
        """Fit cubic chromatic upstream mapA (260 rays) -> 12-ray polar Q_out + 10x10/4x4 & 7x7/3x3 grating Q_in."""
        eps_x, eps_t = 1e-10, 1e-8
        s_p = np.zeros((5, 4), dtype=np.float64)
        s_p[1, 0], s_p[2, 1], s_p[3, 2], s_p[4, 3] = eps_x, eps_x, eps_t, eps_t
        out_ap = _trace_upstream_rk4(
            s_p, np.zeros(5, dtype=np.float64), 0.0, self.c2_ap_z,
            self.lz_all, self.la_all, self.lB_all, START_POTENTIAL_V, self.steps, self.ivs_up,
        )
        m_ap = np.column_stack([
            (out_ap[1] - out_ap[0]) / eps_x, (out_ap[2] - out_ap[0]) / eps_x,
            (out_ap[3] - out_ap[0]) / eps_t, (out_ap[4] - out_ap[0]) / eps_t,
        ])
        sig_e = max(ENERGY_SPREAD_EV / 2.3548, 1e-3)
        dE_span = 3.0 * sig_e + 20.0

        rng = np.random.default_rng(0)
        n_tr = 260
        r = np.sqrt(rng.random(n_tr))
        t = rng.random(n_tr) * (2.0 * math.pi)
        u_tr = np.c_[r * np.cos(t), r * np.sin(t)]
        ang24 = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        u_tr[:24] = np.c_[np.cos(ang24), np.sin(ang24)]
        s_tr = rng.uniform(-3.0, 3.0, (n_tr, 2)) * SIG_S_M
        dE_tr = rng.uniform(-1.0, 1.0, n_tr) * dE_span
        t_tr = np.linalg.solve(m_ap[:2, 2:], (u_tr * AP_RADIUS_M - s_tr @ m_ap[:2, :2].T).T).T
        y_spec = _trace_upstream_rk4(
            np.ascontiguousarray(np.hstack([s_tr, t_tr]), dtype=np.float64),
            np.ascontiguousarray(dE_tr, dtype=np.float64),
            0.0, SPEC_Z_M, self.lz_all, self.la_all, self.lB_all, START_POTENTIAL_V, self.steps, self.ivs_up,
        )
        ok = np.all(np.isfinite(y_spec), axis=1)
        exps = _monomials(4, 3)
        f_tr = _poly_features(np.hstack([u_tr[ok], s_tr[ok] / SIG_S_M]), dE_tr[ok] / dE_span, exps)
        sc = np.abs(f_tr).max(axis=0) + 1e-300
        coef, *_ = np.linalg.lstsq(f_tr / sc, y_spec[ok], rcond=None)
        coef = coef / sc[:, None]

        def eval_map_a(u_in: np.ndarray, s_norm: np.ndarray, dE_val: float) -> np.ndarray:
            x_in = np.hstack([u_in, s_norm])
            dEs = np.full(len(u_in), dE_val / dE_span, dtype=np.float64)
            return _poly_features(x_in, dEs, exps) @ coef

        # 12-node polar Gauss-Legendre disc quadrature (2 radial x 6 azimuthal) for specimen_out & deflectors
        gl_x, gl_w = np.polynomial.legendre.leggauss(2)
        r_nodes = np.sqrt(0.5 * (gl_x + 1.0))
        w_r = 0.5 * gl_w
        th_nodes = (np.arange(6, dtype=np.float64) + 0.5) * (2.0 * math.pi / 6.0)
        u_pol, w_pol = [], []
        for rn, wr in zip(r_nodes, w_r):
            for th in th_nodes:
                u_pol.append([rn * math.cos(th), rn * math.sin(th)])
                w_pol.append(wr / 6.0)
        u_polar = np.array(u_pol, dtype=np.float64)
        w_polar = np.array(w_pol, dtype=np.float64)
        w_polar /= w_polar.sum()

        # Deterministic grating sample (32,768 draws matching public cross-grating geometry)
        rng_mc = np.random.default_rng(20261214)
        n_mc = 32768
        r_mc = np.sqrt(rng_mc.random(n_mc))
        t_mc = rng_mc.random(n_mc) * (2.0 * math.pi)
        u_mc = np.c_[r_mc * np.cos(t_mc), r_mc * np.sin(t_mc)]
        s_mc = rng_mc.normal(0.0, 1.0, (n_mc, 2))

        def assemble_spec_in(y_m: np.ndarray, th_b: float, nb_u: int, nb_b: int) -> tuple[np.ndarray, np.ndarray]:
            mu_m = y_m.mean(axis=0)
            var_m = float(np.sum((y_m[:, :2] - mu_m[:2]) ** 2) / len(y_m))

            def bin_quad(nb: int) -> tuple[np.ndarray, np.ndarray]:
                bx = np.linspace(y_m[:, 0].min() - 1e-12, y_m[:, 0].max() + 1e-12, nb + 1)
                by = np.linspace(y_m[:, 1].min() - 1e-12, y_m[:, 1].max() + 1e-12, nb + 1)
                ix = np.clip(np.searchsorted(bx, y_m[:, 0]) - 1, 0, nb - 1)
                iy = np.clip(np.searchsorted(by, y_m[:, 1]) - 1, 0, nb - 1)
                ql, wl = [], []
                for gx in range(nb):
                    for gy in range(nb):
                        m = (ix == gx) & (iy == gy)
                        cnt = int(m.sum())
                        if cnt > 0:
                            ql.append(y_m[m].mean(axis=0))
                            wl.append(float(cnt))
                qa = np.array(ql, dtype=np.float64)
                wa = np.array(wl, dtype=np.float64)
                wa /= wa.sum()
                var_q = float(wa @ np.sum((qa[:, :2] - mu_m[:2]) ** 2, axis=1))
                sc_q = math.sqrt(var_m / max(var_q, 1e-30))
                return np.ascontiguousarray(mu_m + sc_q * (qa - mu_m), dtype=np.float64), wa

            q_unsc, w_unsc = bin_quad(nb_u)
            q_brg, w_brg = bin_quad(nb_b)
            n_u, n_b = q_unsc.shape[0], q_brg.shape[0]
            q_all = np.empty((n_u + 4 * n_b, 4), dtype=np.float64)
            w_all = np.empty(n_u + 4 * n_b, dtype=np.float64)
            q_all[:n_u] = q_unsc
            w_all[:n_u] = (1.0 - CRYSTAL_SCATTER_FRACTION) * w_unsc
            for q_idx, (kx, ky) in enumerate(((th_b, 0.0), (-th_b, 0.0), (0.0, th_b), (0.0, -th_b))):
                s0 = n_u + q_idx * n_b
                s1 = s0 + n_b
                q_all[s0:s1] = q_brg
                q_all[s0:s1, 2] += kx
                q_all[s0:s1, 3] += ky
                w_all[s0:s1] = (CRYSTAL_SCATTER_FRACTION / 4.0) * w_brg
            return np.ascontiguousarray(q_all), np.ascontiguousarray(w_all)

        quads: dict[float, tuple[np.ndarray, ...]] = {}
        for dE_val in HT_STRATA:
            q_out = np.ascontiguousarray(eval_map_a(u_polar, np.zeros_like(u_polar), dE_val), dtype=np.float64)
            y_mc = eval_map_a(u_mc, s_mc, dE_val)
            fx = np.mod(y_mc[:, 0] / GRATING_PERIOD_M, 1.0) < GRATING_BAR_FRACTION
            fy = np.mod(y_mc[:, 1] / GRATING_PERIOD_M, 1.0) < GRATING_BAR_FRACTION
            y_m = y_mc[~(fx | fy)]
            t_m = float(len(y_m) / len(y_mc))
            th_b = electron_wavelength(BEAM_ENERGY_V + dE_val) / CRYSTAL_D_M
            q_in_fine, w_in_fine = assemble_spec_in(y_m, th_b, 10, 4)
            q_in_coarse, w_in_coarse = assemble_spec_in(y_m, th_b, 7, 3)
            quads[dE_val] = (q_out, w_polar, q_in_fine, w_in_fine, t_m, q_in_coarse, w_in_coarse)
        return quads

    def vector_to_estimates(self, x: np.ndarray, sigma_raw: np.ndarray,
                            *, fit_valid: bool = True) -> dict[str, dict[str, list[float]]]:
        """Convert normalized ``x`` and raw stds into submission ``{el: {param: [val, sigma]}}``."""
        vals = self.p0 + self.sp * np.asarray(x, dtype=np.float64)
        s_vec = np.asarray(sigma_raw, dtype=np.float64)
        out: dict[str, dict[str, list[float]]] = {}
        for (el, par), val, sd in zip(L1_PARAMS, vals, s_vec):
            v_f = float(val)
            if not math.isfinite(v_f):
                continue
            s_ok = bool(fit_valid and math.isfinite(float(sd)) and float(sd) > 0.0)
            out.setdefault(el, {})[par] = [v_f, float(sd) if s_ok else 0.0]
        return out

    def _x_batch_to_params(self, x_batch: np.ndarray) -> dict[str, np.ndarray]:
        xb = np.atleast_2d(np.asarray(x_batch, dtype=np.float64))
        phys = self.p0[None, :] + xb * self.sp[None, :]
        return {f'{el}.{par}': phys[:, j] for j, (el, par) in enumerate(L1_PARAMS)}

    def _unpack_batch_fields(
        self, excs: np.ndarray, u_up: np.ndarray, u_lo: np.ndarray, x_batch: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        params = self._x_batch_to_params(x_batch)
        n_batch = excs.shape[0]
        n_down = len(DOWNSTREAM_LENSES)
        lz = np.empty((n_batch, n_down), dtype=np.float64)
        la = np.empty((n_batch, n_down), dtype=np.float64)
        lb = np.empty((n_batch, n_down), dtype=np.float64)
        for i, name in enumerate(DOWNSTREAM_LENSES):
            if i < 2:  # mini_condenser and objective_lens remain nominal on L1
                lz[:, i] = self.nom_lz6[i]
                la[:, i] = self.nom_la6[i]
                lb[:, i] = self.nom_lB6[i]
            else:
                lz[:, i] = params[f'{name}.z_mm'] * 1e-3
                la[:, i] = np.maximum(params[f'{name}.half_width_mm'], 0.25) * 1e-3
                lb[:, i] = self.nom_lB6[i] * excs[:, i - 2] * params[f'{name}.gain']

        dz_u = params['image_deflector_upper.z_mm'] * 1e-3
        dg_u = params['image_deflector_upper.gain_mT_per_unit'] * 1e-3
        dr_u = np.deg2rad(params['image_deflector_upper.rotation_deg'])
        c_u, s_u = np.cos(dr_u), np.sin(dr_u)
        dBy_u = dg_u * (u_up[:, 0] * c_u - u_up[:, 1] * s_u)
        dBx_u = -dg_u * (u_up[:, 0] * s_u + u_up[:, 1] * c_u)

        dz_l = params['image_deflector_lower.z_mm'] * 1e-3
        dg_l = params['image_deflector_lower.gain_mT_per_unit'] * 1e-3
        dr_l = np.deg2rad(params['image_deflector_lower.rotation_deg'])
        c_l, s_l = np.cos(dr_l), np.sin(dr_l)
        dBy_l = dg_l * (u_lo[:, 0] * c_l - u_lo[:, 1] * s_l)
        dBx_l = -dg_l * (u_lo[:, 0] * s_l + u_lo[:, 1] * c_l)
        return lz, la, lb, dz_u, dBx_u, dBy_u, dz_l, dBx_l, dBy_l

    def predict_batch(self, excs: np.ndarray, dE: np.ndarray, u_up: np.ndarray, u_lo: np.ndarray,
                      x_batch: np.ndarray, px: float, *, use_numba: bool = True,
                      coarse_spec_in: bool = False, return_max_r: bool = False) -> Any:
        """Predict 12 camera observables per row via batched 3D RK4 quadrature over HT strata."""
        excs = np.atleast_2d(np.asarray(excs, dtype=np.float64))
        dE = np.asarray(dE, dtype=np.float64).ravel()
        u_up = np.atleast_2d(np.asarray(u_up, dtype=np.float64))
        u_lo = np.atleast_2d(np.asarray(u_lo, dtype=np.float64))
        n_batch = len(dE)

        lz, la, lb, dz_u, dBx_u, dBy_u, dz_l, dBx_l, dBy_l = self._unpack_batch_fields(excs, u_up, u_lo, x_batch)
        phi = BEAM_ENERGY_V + dE
        px2_12 = (px * px) / 12.0
        prop = _trace_rays_numba if (use_numba and _trace_rays_numba is not None) else _trace_rays_numpy

        out = np.full((n_batch, N_OBS), np.nan, dtype=np.float64)
        max_r = np.ones(n_batch, dtype=np.float64)

        for dEv in HT_STRATA:
            idx = np.flatnonzero(dE == dEv)
            if not len(idx):
                continue
            q_out, w_out, q_in_f, w_in_f, _, q_in_c, w_in_c = self.quads[dEv]
            q_in, w_in = (q_in_c, w_in_c) if coarse_spec_in else (q_in_f, w_in_f)
            n_o, n_i = len(w_out), len(w_in)
            st_pack = np.vstack([q_out, q_out, q_out, q_in])
            states_b = np.ascontiguousarray(np.broadcast_to(st_pack[None, :, :], (len(idx), len(st_pack), 4)))
            mode_flags = np.empty(3 * n_o + n_i, dtype=np.int64)
            mode_flags[:n_o] = 0
            mode_flags[n_o:2 * n_o] = 1
            mode_flags[2 * n_o:3 * n_o] = 2
            mode_flags[3 * n_o:] = 0

            xr, yr, alive = prop(
                self.z_nodes, lz[idx], la[idx], lb[idx],
                dz_u[idx], dBx_u[idx], dBy_u[idx],
                dz_l[idx], dBx_l[idx], dBy_l[idx],
                phi[idx], states_b, mode_flags, CAMERA_Z_M,
            )
            ok_row = np.all(alive, axis=1) & np.all(np.isfinite(xr), axis=1) & np.all(np.isfinite(yr), axis=1)
            row_mr = np.nanmax(np.maximum(np.abs(np.where(alive, xr, 1.0)), np.abs(np.where(alive, yr, 1.0))), axis=1)
            max_r[idx] = row_mr

            if not np.any(ok_row):
                continue
            valid_pos = np.flatnonzero(ok_row)
            g_idx = idx[valid_pos]
            xv, yv = xr[valid_pos], yr[valid_pos]

            s0, sU, sL = slice(0, n_o), slice(n_o, 2 * n_o), slice(2 * n_o, 3 * n_o)
            sS = slice(3 * n_o, 3 * n_o + n_i)
            cx0, cy0, rho0, _, _ = _moments_from_xy(xv[:, s0], yv[:, s0], w_out, px2_12, False)
            cxU, cyU, rhoU, _, _ = _moments_from_xy(xv[:, sU], yv[:, sU], w_out, px2_12, False)
            cxL, cyL, rhoL, _, _ = _moments_from_xy(xv[:, sL], yv[:, sL], w_out, px2_12, False)
            cxS, cyS, rhoS, b4r, b4i = _moments_from_xy(xv[:, sS], yv[:, sS], w_in, px2_12, True)

            out[g_idx, 0] = rho0
            out[g_idx, 1] = cxS - cx0
            out[g_idx, 2] = cyS - cy0
            out[g_idx, 3] = rhoS
            out[g_idx, 4] = b4r
            out[g_idx, 5] = b4i
            out[g_idx, 6] = cxU - cx0
            out[g_idx, 7] = cyU - cy0
            out[g_idx, 8] = rhoU
            out[g_idx, 9] = cxL - cx0
            out[g_idx, 10] = cyL - cy0
            out[g_idx, 11] = rhoL

        return (out, max_r) if return_max_r else out

    def _predict_single_deflector_batch(
        self, excs: np.ndarray, dE: np.ndarray, u_up: np.ndarray, u_lo: np.ndarray,
        x_batch: np.ndarray, px: float, frame: str, *, use_numba: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trace only ``fU`` or ``fL`` (24 rays/row) for fast exact-sparsity deflector Jacobian columns."""
        excs = np.atleast_2d(np.asarray(excs, dtype=np.float64))
        dE = np.asarray(dE, dtype=np.float64).ravel()
        u_up = np.atleast_2d(np.asarray(u_up, dtype=np.float64))
        u_lo = np.atleast_2d(np.asarray(u_lo, dtype=np.float64))
        n_batch = len(dE)

        lz, la, lb, dz_u, dBx_u, dBy_u, dz_l, dBx_l, dBy_l = self._unpack_batch_fields(excs, u_up, u_lo, x_batch)
        phi = BEAM_ENERGY_V + dE
        px2_12 = (px * px) / 12.0
        prop = _trace_rays_numba if (use_numba and _trace_rays_numba is not None) else _trace_rays_numpy
        flag_val = 0 if frame == 'f0' else (1 if frame == 'fU' else 2)

        cx = np.full(n_batch, np.nan, dtype=np.float64)
        cy = np.full(n_batch, np.nan, dtype=np.float64)
        rho = np.full(n_batch, np.nan, dtype=np.float64)
        for dEv in HT_STRATA:
            idx = np.flatnonzero(dE == dEv)
            if not len(idx):
                continue
            q_out, w_out = self.quads[dEv][0], self.quads[dEv][1]
            states_b = np.ascontiguousarray(np.broadcast_to(q_out[None, :, :], (len(idx), len(w_out), 4)))
            mode_flags = np.full(len(w_out), flag_val, dtype=np.int64)
            xr, yr, alive = prop(
                self.z_nodes, lz[idx], la[idx], lb[idx],
                dz_u[idx], dBx_u[idx], dBy_u[idx],
                dz_l[idx], dBx_l[idx], dBy_l[idx],
                phi[idx], states_b, mode_flags, CAMERA_Z_M,
            )
            ok_row = np.all(alive, axis=1) & np.all(np.isfinite(xr), axis=1) & np.all(np.isfinite(yr), axis=1)
            if np.any(ok_row):
                vp = np.flatnonzero(ok_row)
                g_idx = idx[vp]
                cxi, cyi, rhoi, _, _ = _moments_from_xy(xr[vp], yr[vp], w_out, px2_12, False)
                cx[g_idx], cy[g_idx], rho[g_idx] = cxi, cyi, rhoi
        return cx, cy, rho

    def predict_at_x(self, excs: np.ndarray, dE: np.ndarray, u_up: np.ndarray, u_lo: np.ndarray,
                     x: np.ndarray, px: float, *, coarse_spec_in: bool = False) -> np.ndarray:
        """Predict `(B, 12)` observables for a single 18-vector ``x``."""
        n_cfg = len(dE)
        x_b = np.broadcast_to(np.asarray(x, dtype=np.float64)[None, :], (n_cfg, len(L1_PARAMS)))
        return self.predict_batch(excs, dE, u_up, u_lo, x_b, px, coarse_spec_in=coarse_spec_in)

    def jacobian_at_x(self, excs: np.ndarray, dE: np.ndarray, u_up: np.ndarray, u_lo: np.ndarray,
                      x: np.ndarray, px: float, h_fd: float = 2e-3, central: bool = False,
                      y0_base: np.ndarray | None = None,
                      coarse_spec_in: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(y0, J)`` with ``(B, 12)`` predictions and ``(B, 12, 18)`` exact-sparsity Jacobian."""
        excs = np.atleast_2d(np.asarray(excs, dtype=np.float64))
        dE = np.asarray(dE, dtype=np.float64).ravel()
        u_up = np.atleast_2d(np.asarray(u_up, dtype=np.float64))
        u_lo = np.atleast_2d(np.asarray(u_lo, dtype=np.float64))
        n_cfg = len(dE)
        x = np.asarray(x, dtype=np.float64)
        n_par = len(L1_PARAMS)
        j_all = np.zeros((n_cfg, N_OBS, n_par), dtype=np.float64)

        # Base evaluation + 12 lens parameters (cols 0..11)
        x_shifts = [x.copy()] if y0_base is None else []
        lens_cols = list(range(12))
        for j in lens_cols:
            xp = x.copy()
            xp[j] += h_fd
            x_shifts.append(xp)
            if central:
                xm = x.copy()
                xm[j] -= h_fd
                x_shifts.append(xm)

        x_mat = np.vstack(x_shifts)
        n_slots = len(x_mat)
        y_big = self.predict_batch(
            np.tile(excs, (n_slots, 1)),
            np.tile(dE, n_slots),
            np.tile(u_up, (n_slots, 1)),
            np.tile(u_lo, (n_slots, 1)),
            np.repeat(x_mat, n_cfg, axis=0),
            px,
            coarse_spec_in=coarse_spec_in,
        ).reshape(n_slots, n_cfg, N_OBS)

        pos = 0
        if y0_base is None:
            y0 = y_big[0]
            pos = 1
        else:
            y0 = np.asarray(y0_base, dtype=np.float64)

        for j in lens_cols:
            yp = y_big[pos]
            pos += 1
            if central:
                ym = y_big[pos]
                pos += 1
                diff = (yp - ym) / (2.0 * h_fd)
                diff = np.where(np.isfinite(diff), diff, (yp - y0) / h_fd)
                diff = np.where(np.isfinite(diff), diff, (y0 - ym) / h_fd)
            else:
                diff = (yp - y0) / h_fd
            if not np.all(np.isfinite(diff)) and np.all(np.isfinite(y0)):
                alt_steps = (
                    ((0.25 * h_fd, True), (-0.25 * h_fd, False), (0.25 * h_fd, False))
                    if central
                    else ((-h_fd, False), (0.25 * h_fd, False), (-0.25 * h_fd, False))
                )
                for step_d, is_cen in alt_steps:
                    if is_cen:
                        x_retry = np.vstack([x.copy(), x.copy()])
                        x_retry[0, j] += step_d
                        x_retry[1, j] -= step_d
                        yr = self.predict_batch(
                            np.tile(excs, (2, 1)), np.tile(dE, 2),
                            np.tile(u_up, (2, 1)), np.tile(u_lo, (2, 1)),
                            np.repeat(x_retry, n_cfg, axis=0), px, coarse_spec_in=coarse_spec_in,
                        ).reshape(2, n_cfg, N_OBS)
                        cand = (yr[0] - yr[1]) / (2.0 * step_d)
                    else:
                        xr = x.copy()
                        xr[j] += step_d
                        yr = self.predict_batch(
                            excs, dE, u_up, u_lo,
                            np.repeat(xr[None, :], n_cfg, axis=0), px, coarse_spec_in=coarse_spec_in,
                        )
                        cand = (yr - y0) / step_d
                    diff = np.where(np.isfinite(diff), diff, cand)
                    if np.all(np.isfinite(diff)):
                        break
            j_all[:, :, j] = diff

        # Exact deflector sparsity: cols 12..14 only touch fU (rows 6,7,8), cols 15..17 only touch fL (rows 9,10,11)
        # Obtain base cx0, cy0 by evaluating f0 at x (shared by fU and fL differences)
        x_b1 = np.broadcast_to(x[None, :], (n_cfg, n_par))
        cx0, cy0, _ = self._predict_single_deflector_batch(excs, dE, u_up, u_lo, x_b1, px, 'f0')

        for frame_name, cols, r0_idx in (('fU', (12, 13, 14), 6), ('fL', (15, 16, 17), 9)):
            x_d_shifts = []
            for j in cols:
                xp = x.copy()
                xp[j] += h_fd
                x_d_shifts.append(xp)
                if central:
                    xm = x.copy()
                    xm[j] -= h_fd
                    x_d_shifts.append(xm)
            x_d_mat = np.vstack(x_d_shifts)
            n_ds = len(x_d_mat)
            cxd, cyd, rhd = self._predict_single_deflector_batch(
                np.tile(excs, (n_ds, 1)),
                np.tile(dE, n_ds),
                np.tile(u_up, (n_ds, 1)),
                np.tile(u_lo, (n_ds, 1)),
                np.repeat(x_d_mat, n_cfg, axis=0),
                px,
                frame_name,
            )
            cxd = cxd.reshape(n_ds, n_cfg)
            cyd = cyd.reshape(n_ds, n_cfg)
            rhd = rhd.reshape(n_ds, n_cfg)
            sx0, sy0, rh0 = y0[:, r0_idx], y0[:, r0_idx + 1], y0[:, r0_idx + 2]
            dpos = 0
            for j in cols:
                sxp, syp, rhp = cxd[dpos] - cx0, cyd[dpos] - cy0, rhd[dpos]
                dpos += 1
                if central:
                    sxm, sym, rhm = cxd[dpos] - cx0, cyd[dpos] - cy0, rhd[dpos]
                    dpos += 1
                    dx = np.where(np.isfinite(sxp - sxm), (sxp - sxm) / (2.0 * h_fd), (sxp - sx0) / h_fd)
                    dy = np.where(np.isfinite(syp - sym), (syp - sym) / (2.0 * h_fd), (syp - sy0) / h_fd)
                    dr = np.where(np.isfinite(rhp - rhm), (rhp - rhm) / (2.0 * h_fd), (rhp - rh0) / h_fd)
                    dx = np.where(np.isfinite(dx), dx, (sx0 - sxm) / h_fd)
                    dy = np.where(np.isfinite(dy), dy, (sy0 - sym) / h_fd)
                    dr = np.where(np.isfinite(dr), dr, (rh0 - rhm) / h_fd)
                else:
                    dx = (sxp - sx0) / h_fd
                    dy = (syp - sy0) / h_fd
                    dr = (rhp - rh0) / h_fd
                if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(dy)) and np.all(np.isfinite(dr))):
                    for step_d in ((-h_fd,) if not central else ()) + (0.25 * h_fd, -0.25 * h_fd):
                        xr = x.copy()
                        xr[j] += step_d
                        cxr, cyr, rhr = self._predict_single_deflector_batch(
                            excs, dE, u_up, u_lo, np.repeat(xr[None, :], n_cfg, axis=0), px, frame_name,
                        )
                        sxr, syr = cxr - cx0, cyr - cy0
                        dx = np.where(np.isfinite(dx), dx, (sxr - sx0) / step_d)
                        dy = np.where(np.isfinite(dy), dy, (syr - sy0) / step_d)
                        dr = np.where(np.isfinite(dr), dr, (rhr - rh0) / step_d)
                        if np.all(np.isfinite(dx)) and np.all(np.isfinite(dy)) and np.all(np.isfinite(dr)):
                            break
                j_all[:, r0_idx, j] = dx
                j_all[:, r0_idx + 1, j] = dy
                j_all[:, r0_idx + 2, j] = dr

        return y0, j_all


# ---------------------------------------------------------------- deterministic 64-block Halton pool
def _halton(index: int, base: int) -> float:
    factor, out = 1.0, 0.0
    while index > 0:
        factor /= base
        out += factor * (index % base)
        index //= base
    return out


def build_candidate_pool(model: ColumnForwardModel, px: float = BASE_PX_M * DEFAULT_BINNING,
                         n_try: int = 800) -> dict[str, np.ndarray]:
    """Build deterministic 64-block Halton pool screened purely from nominal + ±1.5 sigma prior bounds."""
    cand_e = np.array([[0.2 + 1.6 * _halton(i, b) for b in (2, 3, 5, 7)] for i in range(1, n_try + 1)],
                      dtype=np.float64)
    cand_de = np.array([HT_STRATA[i % 3] for i in range(n_try)], dtype=np.float64)
    # Match alternating deflector axis parity within every HT stratum: (index // 3) % 2
    cand_axis = np.array([(i // 3) % 2 for i in range(n_try)], dtype=np.int64)
    u1 = np.where(cand_axis[:, None] == 0, np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]))

    x_zero = np.zeros((n_try, len(L1_PARAMS)), dtype=np.float64)
    y1 = model.predict_batch(cand_e, cand_de, u1, u1, x_zero, px, coarse_spec_in=True)

    r_u1 = np.hypot(y1[:, 6], y1[:, 7])
    r_l1 = np.hypot(y1[:, 9], y1[:, 10])
    min_radius = max(2.0 * px, 0.26e-3)
    pre_ok = (
        np.all(np.isfinite(y1), axis=1)
        & (y1[:, 0] >= min_radius) & (y1[:, 0] <= 4.0e-3)
        & (y1[:, 3] >= min_radius) & (y1[:, 3] <= 6.5e-3)
        & (r_u1 * 10.0 >= 1.2e-3) & (r_l1 * 10.0 >= 1.2e-3)
    )
    pre_idx = np.flatnonzero(pre_ok)
    if len(pre_idx) < POOL_SIZE:
        raise RuntimeError(f'nominal candidate pre-screen too small: {len(pre_idx)} < {POOL_SIZE}')

    # Take first 160 pre-screened candidates for scaled deflector drive + nominal/robust FOV checks
    sub_idx = pre_idx[:160]
    sub_e, sub_de, sub_axis = cand_e[sub_idx], cand_de[sub_idx], cand_axis[sub_idx]
    amp_u = np.minimum(10.0, 5.5e-3 / np.maximum(r_u1[sub_idx], 1e-12))
    amp_l = np.minimum(10.0, 5.5e-3 / np.maximum(r_l1[sub_idx], 1e-12))
    sub_uu = np.zeros((len(sub_idx), 2), dtype=np.float64)
    sub_ul = np.zeros((len(sub_idx), 2), dtype=np.float64)
    sub_uu[sub_axis == 0, 0] = amp_u[sub_axis == 0]
    sub_uu[sub_axis == 1, 1] = amp_u[sub_axis == 1]
    sub_ul[sub_axis == 0, 0] = amp_l[sub_axis == 0]
    sub_ul[sub_axis == 1, 1] = amp_l[sub_axis == 1]

    y2, mr2 = model.predict_batch(
        sub_e, sub_de, sub_uu, sub_ul, np.zeros((len(sub_idx), len(L1_PARAMS)), dtype=np.float64),
        px, coarse_spec_in=True, return_max_r=True,
    )
    ok_nom = np.all(np.isfinite(y2), axis=1) & (mr2 <= 18.5e-3) & (y2[:, 8] <= 5.5e-3) & (y2[:, 11] <= 5.5e-3)
    rob_pool = np.flatnonzero(ok_nom)[:120]

    rng_rob = np.random.default_rng(2026121599)
    rob_x = np.clip(rng_rob.normal(0.0, 1.0, (6, len(L1_PARAMS))), -1.5, 1.5)
    rob_ok = np.ones(len(rob_pool), dtype=bool)
    e_r, de_r, uu_r, ul_r = sub_e[rob_pool], sub_de[rob_pool], sub_uu[rob_pool], sub_ul[rob_pool]
    for xc in rob_x:
        yr, mrr = model.predict_batch(
            e_r, de_r, uu_r, ul_r, np.tile(xc, (len(rob_pool), 1)), px, coarse_spec_in=True, return_max_r=True,
        )
        rob_ok &= np.all(np.isfinite(yr), axis=1) & (mrr <= 25.5e-3) & (yr[:, 0] >= 0.16e-3)
    surv_idx = rob_pool[rob_ok]

    # Select exact stratum order (22, 21, 21) matching [-20, 0, +20, ...]
    by_ht = {v: [int(i) for i in surv_idx if sub_de[i] == v] for v in HT_STRATA}
    pos = {v: 0 for v in HT_STRATA}
    selected: list[int] = []
    for k in range(POOL_SIZE):
        stratum = HT_STRATA[k % 3]
        if pos[stratum] >= len(by_ht[stratum]):
            raise RuntimeError(f'insufficient robust candidates in HT stratum {stratum}')
        selected.append(by_ht[stratum][pos[stratum]])
        pos[stratum] += 1
    sel = np.array(selected, dtype=int)
    return {
        'excs': sub_e[sel],
        'dE': sub_de[sel],
        'u_up': sub_uu[sel],
        'u_lo': sub_ul[sel],
    }


# ---------------------------------------------------------------- camera moment extraction & 12x12 shared-ref whitening
def extract_frame_moments(frame: dict[str, Any]) -> dict[str, Any]:
    """Compute vectorized zeroth, first, second, border, and 4th complex central moments of one frame."""
    arr = np.asarray(frame['arrays']['camera'], dtype=np.float64)
    summary = frame['summary']
    npx, px = arr.shape[0], float(summary['pixel_size_m'])
    electrons = float(summary.get('electrons', 0.0))
    tot = float(arr.sum())
    if tot <= 0.0 or npx < 6:
        return {
            'tot': 0.0, 'electrons': electrons, 'frac': 0.0, 'edge': 1.0,
            'cx': 0.0, 'cy': 0.0, 'rho': 0.0, 'b4_re': 0.0, 'b4_im': 0.0, 'qok': False,
        }
    half = 0.5 * npx * px
    xs = (np.arange(npx, dtype=np.float64) + 0.5) * px - half
    ys = half - (np.arange(npx, dtype=np.float64) + 0.5) * px
    wx = arr.sum(axis=0)
    wy = arr.sum(axis=1)
    cx = float((wx @ xs) / tot)
    cy = float((wy @ ys) / tot)
    dx = xs - cx
    dy = ys - cy
    dx2 = dx * dx
    dy2 = dy * dy
    vx = float((wx @ dx2) / tot)
    vy = float((wy @ dy2) / tot)
    rho = math.sqrt(max(0.5 * (vx + vy), 0.0))
    edge_sum = (
        float(arr[:3, :].sum())
        + float(arr[-3:, :].sum())
        + float(arr[3:-3, :3].sum())
        + float(arr[3:-3, -3:].sum())
    )
    m40 = float((wx @ (dx2 * dx2)) / tot)
    m04 = float((wy @ (dy2 * dy2)) / tot)
    m22 = float((dy2 @ (arr @ dx2)) / tot)
    m31 = float((dy @ (arr @ (dx2 * dx))) / tot)
    m13 = float(((dy2 * dy) @ (arr @ dx)) / tot)
    q4_re = m40 - 6.0 * m22 + m04
    q4_im = 4.0 * m31 - 4.0 * m13
    denom = max(rho * rho * rho, 1e-12)
    qok = bool(summary.get('quality_ok', tot >= MIN_QUALITY_COUNTS))
    return {
        'tot': tot,
        'electrons': electrons,
        'frac': float(tot / max(electrons, 1.0)),
        'edge': float(edge_sum / tot),
        'cx': cx,
        'cy': cy,
        'rho': rho,
        'b4_re': float(q4_re / denom),
        'b4_im': float(q4_im / denom),
        'qok': qok,
    }


def _block_covariance(m0: dict[str, Any], mi: dict[str, Any],
                      m_u: dict[str, Any], m_l: dict[str, Any]) -> np.ndarray:
    """Shared-reference ``12x12`` observation covariance coupling ``(dc, sU, sL)`` + shot-noise scaling.

    Observables: ``[0:rho0, 1:dcx, 2:dcy, 3:rhoS, 4:b4_re, 5:b4_im, 6:sUx, 7:sUy, 8:rhoU, 9:sLx, 10:sLy, 11:rhoL]``.
    Triplets ``(1, 6, 9)`` (x-shifts minus ``cx0``) and ``(2, 7, 10)`` (y-shifts minus ``cy0``) share exact
    rank-1 Frame-0 reference variance ``v0_c``. Variances combine 0-seed parity quadrature floors with physical
    ``1 / tot`` electron shot-noise terms so low-dose runs (e.g., Stress S1) scale automatically.
    """
    rho0 = max(float(m0['rho']), 1e-6)
    rhoS = max(float(mi['rho']), 1e-6)
    rhoU = max(float(m_u['rho']), 1e-6)
    rhoL = max(float(m_l['rho']), 1e-6)
    r_u = max(math.hypot(float(m_u['cx']) - float(m0['cx']), float(m_u['cy']) - float(m0['cy'])), 1e-6)
    r_l = max(math.hypot(float(m_l['cx']) - float(m0['cx']), float(m_l['cy']) - float(m0['cy'])), 1e-6)

    tot0 = max(min(float(m0.get('tot', 6e5)), 1e6), 1.0)
    totS = max(min(float(mi.get('tot', 2.5e5)), 1e6), 1.0)
    totU = max(min(float(m_u.get('tot', 6e5)), 1e6), 1.0)
    totL = max(min(float(m_l.get('tot', 6e5)), 1e6), 1.0)

    v_c0 = max(4.5e-6, 0.0022 * rho0) ** 2 + (rho0 * rho0) / tot0
    v_cS = max(8.0e-6, 0.0045 * rhoS) ** 2 + (rhoS * rhoS) / totS
    v_cU = max(5.5e-6, 0.0025 * rhoU, 0.0012 * r_u) ** 2 + (rhoU * rhoU) / totU
    v_cL = max(5.5e-6, 0.0025 * rhoL, 0.0012 * r_l) ** 2 + (rhoL * rhoL) / totL

    v_rho0 = max(2.5e-6, 0.0016 * rho0) ** 2 + 0.5 * (rho0 * rho0) / tot0
    v_rhoS = max(6.5e-6, 0.0038 * rhoS) ** 2 + 0.5 * (rhoS * rhoS) / totS
    v_rhoU = max(2.5e-6, 0.0016 * rhoU) ** 2 + 0.5 * (rhoU * rhoU) / totU
    v_rhoL = max(2.5e-6, 0.0016 * rhoL) ** 2 + 0.5 * (rhoL * rhoL) / totL
    v_b4 = max(105.0e-6, 0.060 * rhoS) ** 2 + 12.0 * (rhoS * rhoS) / totS

    cov = np.zeros((N_OBS, N_OBS), dtype=np.float64)
    cov[0, 0] = v_rho0
    cov[3, 3] = v_rhoS
    cov[4, 4] = v_b4
    cov[5, 5] = v_b4
    cov[8, 8] = v_rhoU
    cov[11, 11] = v_rhoL

    diag_shift = (v_cS, v_cU, v_cL)
    for grp in ((1, 6, 9), (2, 7, 10)):
        for a, ia in enumerate(grp):
            for b, ib in enumerate(grp):
                cov[ia, ib] = v_c0 + (diag_shift[a] if a == b else 0.0)
    return cov


def _whiten_block(cov_12: np.ndarray, mask_12: np.ndarray,
                  extra_var_scale: np.ndarray | None = None) -> np.ndarray:
    """Return whitening matrix ``W`` ``(n_valid, 12)`` such that ``W @ diff`` has unit covariance."""
    idx = np.flatnonzero(mask_12)
    if not len(idx):
        return np.zeros((0, N_OBS), dtype=np.float64)
    sub_cov = cov_12[np.ix_(idx, idx)].copy()
    if extra_var_scale is not None:
        s = np.sqrt(np.clip(extra_var_scale[idx], 0.80, 2.50))
        sub_cov = sub_cov * np.outer(s, s)
    sub_cov[np.diag_indices_from(sub_cov)] += 1e-18
    chol = np.linalg.cholesky(sub_cov)
    if solve_triangular is not None:
        inv_l = solve_triangular(chol, np.eye(len(idx)), lower=True)
    else:
        inv_l = np.linalg.inv(chol)
    w_full = np.zeros((len(idx), N_OBS), dtype=np.float64)
    w_full[:, idx] = inv_l
    return w_full


# ---------------------------------------------------------------- closed-loop acquisition block
def _act_checked(env: Any, action: str, /, **params: Any) -> dict[str, Any]:
    res = env.act(action, **params)
    if not res.get('ok'):
        raise RuntimeError(f'action {action} rejected: {res.get("error")}')
    return res


def acquire_block(env: Any, model: ColumnForwardModel, pool: dict[str, np.ndarray], pool_idx: int,
                  px: float, exposure_s: float = DEFAULT_EXPOSURE_S, gain_hint: float = 0.0) -> dict[str, Any]:
    """Execute exact 4-frame protocol block at ``pool_idx`` and return extracted observables, covariance & masks."""
    exc = pool['excs'][pool_idx]
    dE = float(pool['dE'][pool_idx])
    u_u = pool['u_up'][pool_idx]
    u_l = pool['u_lo'][pool_idx]
    t_m = float(model.spec_stats[dE]['T_m'])

    _act_checked(env, 'reset_commands')
    for name, val in zip(L1_LENSES, exc):
        _act_checked(env, 'set_lens', name=name, excitation=float(np.clip(val, 0.0, 2.0)))
    _act_checked(env, 'set_ht_offset', volts=float(np.clip(dE, -20.0, 20.0)))

    _act_checked(env, 'set_specimen', inserted=False)
    f0 = _act_checked(env, 'acquire', exposure_s=float(exposure_s), binning=DEFAULT_BINNING)
    m0 = extract_frame_moments(f0)

    _act_checked(
        env, 'set_deflector', name='image_deflector_upper',
        x=float(np.clip(u_u[0], -10.0, 10.0)), y=float(np.clip(u_u[1], -10.0, 10.0)),
    )
    f_u = _act_checked(env, 'acquire', exposure_s=float(exposure_s), binning=DEFAULT_BINNING)
    _act_checked(env, 'set_deflector', name='image_deflector_upper', x=0.0, y=0.0)
    m_u = extract_frame_moments(f_u)

    _act_checked(
        env, 'set_deflector', name='image_deflector_lower',
        x=float(np.clip(u_l[0], -10.0, 10.0)), y=float(np.clip(u_l[1], -10.0, 10.0)),
    )
    f_l = _act_checked(env, 'acquire', exposure_s=float(exposure_s), binning=DEFAULT_BINNING)
    _act_checked(env, 'set_deflector', name='image_deflector_lower', x=0.0, y=0.0)
    m_l = extract_frame_moments(f_l)

    _act_checked(env, 'set_specimen', inserted=True)
    f_i = _act_checked(env, 'acquire', exposure_s=float(exposure_s), binning=DEFAULT_BINNING)
    mi = extract_frame_moments(f_i)

    low_count_frames = sum(1 for m in (m0, m_u, m_l, mi) if not m['qok'])
    ratio = float(mi['tot'] / max(m0['tot'], 1.0))
    clipped_frames = (
        sum(1 for m in (m0, m_u, m_l) if m['edge'] >= 2e-3 or m['frac'] <= 0.94)
        + (1 if (mi['edge'] >= 2e-3 or abs(ratio - t_m) >= 0.06) else 0)
    )

    ok0 = m0['qok'] and (m0['frac'] > 0.94) and (m0['edge'] < 2e-3) and (m0['rho'] >= 0.5 * px)
    ok_u = ok0 and m_u['qok'] and (m_u['frac'] > 0.94) and (m_u['edge'] < 2e-3)
    ok_l = ok0 and m_l['qok'] and (m_l['frac'] > 0.94) and (m_l['edge'] < 2e-3)
    ok_s = ok0 and mi['qok'] and (mi['edge'] < 2e-3) and (abs(ratio - t_m) < 0.06)

    y_obs = np.array([
        m0['rho'],
        mi['cx'] - m0['cx'],
        mi['cy'] - m0['cy'],
        mi['rho'],
        mi['b4_re'],
        mi['b4_im'],
        m_u['cx'] - m0['cx'],
        m_u['cy'] - m0['cy'],
        m_u['rho'],
        m_l['cx'] - m0['cx'],
        m_l['cy'] - m0['cy'],
        m_l['rho'],
    ], dtype=np.float64)
    mask = np.array([ok0, ok_s, ok_s, ok_s, ok_s, ok_s, ok_u, ok_u, ok_u, ok_l, ok_l, ok_l], dtype=bool)
    cov = _block_covariance(m0, mi, m_u, m_l)
    return {
        'pool_idx': int(pool_idx),
        'exc': exc,
        'dE': dE,
        'u_up': u_u,
        'u_lo': u_l,
        'y_obs': y_obs,
        'mask': mask,
        'cov': cov,
        'ratio': ratio,
        't_m': t_m,
        'gain_hint': float(gain_hint),
        'm0': m0,
        'mi': mi,
        'm_u': m_u,
        'm_l': m_l,
        'low_count_frames': int(low_count_frames),
        'clipped_frames': int(clipped_frames),
        'electrons_sum': float(m0['electrons'] + m_u['electrons'] + m_l['electrons'] + mi['electrons']),
    }


# ---------------------------------------------------------------- linear algebra & regularized LM-GN solver
def _solve_spd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_sym = 0.5 * (a + a.T)
    if cho_factor is not None and cho_solve is not None:
        try:
            c_low = cho_factor(a_sym, lower=True, check_finite=False)
            return cho_solve(c_low, b, check_finite=False)
        except np.linalg.LinAlgError:
            pass
    return np.linalg.solve(a_sym + 1e-9 * np.eye(a.shape[0]), b)


def _schur_axial(h_mat: np.ndarray) -> np.ndarray:
    h_zz = h_mat[np.ix_(AXIAL_Z_INDICES, AXIAL_Z_INDICES)]
    h_zq = h_mat[np.ix_(AXIAL_Z_INDICES, NUISANCE_INDICES)]
    h_qq = h_mat[np.ix_(NUISANCE_INDICES, NUISANCE_INDICES)]
    s = h_zz - h_zq @ _solve_spd(h_qq, h_zq.T)
    return 0.5 * (s + s.T)


def _assemble_whitened(records: list[dict[str, Any]], pred: np.ndarray, j_all: np.ndarray | None,
                       var_scales: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Assemble whitened residual vector ``r_w`` and weighted Jacobian ``J_w`` across valid block rows."""
    r_parts: list[np.ndarray] = []
    j_parts: list[np.ndarray] = []
    for k, rec in enumerate(records):
        v_s = None if var_scales is None else var_scales[k]
        w_blk = rec['W'] if (v_s is None and 'W' in rec) else _whiten_block(rec['cov'], rec['mask'], v_s)
        if 'W' not in rec and v_s is None:
            rec['W'] = w_blk
        if not w_blk.shape[0]:
            continue
        r_parts.append(w_blk @ (pred[k] - rec['y_obs']))
        if j_all is not None:
            j_parts.append(w_blk @ j_all[k])
    if not r_parts:
        empty_r = np.zeros(0, dtype=np.float64)
        return empty_r, (np.zeros((0, len(L1_PARAMS)), dtype=np.float64) if j_all is not None else None)
    r_vec = np.concatenate(r_parts)
    j_mat = np.vstack(j_parts) if j_all is not None else None
    return r_vec, j_mat


def _finite_or_none(val: Any) -> float | None:
    """Return a finite Python ``float`` or ``None`` so JSON/sandbox encoding never sees NaN/Inf."""
    if val is None:
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _svd_values(mat: np.ndarray, n_par: int) -> list[float]:
    """Compute singular values with eigvalsh fallback and finite sanitization."""
    if mat.size == 0:
        return [0.0] * n_par
    safe = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    try:
        sv_arr = np.linalg.svd(safe, compute_uv=False)
    except np.linalg.LinAlgError:
        eigs = np.linalg.eigvalsh(safe.T @ safe)
        sv_arr = np.sqrt(np.maximum(eigs[::-1], 0.0))
    vals = [float(v) if math.isfinite(float(v)) else 0.0 for v in sv_arr]
    if len(vals) < n_par:
        vals.extend([0.0] * (n_par - len(vals)))
    return vals[:n_par]


def _invalid_fit_payload(
    n_par: int, n_blocks: int, n_valid: int, c_nom_report: float | None,
    *, x: np.ndarray | None = None, lm_iters: int = 0, step_halving_accepted: int = 0,
    invalid_reason: str = 'nonfinite_fit',
    pred_final: np.ndarray | None = None, j_raw_final: np.ndarray | None = None,
) -> dict[str, Any]:
    nan_par = np.full(n_par, np.nan, dtype=np.float64)
    return {
        'x': np.zeros(n_par, dtype=np.float64) if x is None else x,
        'H': np.eye(n_par, dtype=np.float64),
        'cov': np.full((n_par, n_par), np.nan, dtype=np.float64),
        's_raw': nan_par,
        'sd_rel': nan_par.copy(),
        's_raw_valid': [False] * n_par,
        'fit_valid': False,
        'invalid_reason': invalid_reason,
        'chi2': None,
        'n_valid': int(n_valid),
        'cost_nom': _finite_or_none(c_nom_report),
        'cost_final': None,
        'lm_iters': int(lm_iters),
        'converged': False,
        'step_halving_accepted': int(step_halving_accepted),
        'sv_data': [0.0] * n_par,
        'step_halving_rel_diff': None,
        'pred_final': np.zeros((n_blocks, N_OBS), dtype=np.float64) if pred_final is None else pred_final,
        'j_raw_final': np.zeros((n_blocks, N_OBS, n_par), dtype=np.float64) if j_raw_final is None else j_raw_final,
    }


def _fit_from_records(model: ColumnForwardModel, records: list[dict[str, Any]], px: float,
                      x_init: np.ndarray | None = None, max_iters: int = 30,
                      var_scales: list[np.ndarray] | None = None,
                      step_halving: bool = True,
                      evaluate_from_zero: bool = True,
                      step_tol: float = 5e-4,
                      coarse_spec_in: bool = False) -> dict[str, Any]:
    """Prior-regularized LM-GN solver with step-halving line search, central Hessian & MF-5 validity."""
    n_par = len(L1_PARAMS)
    if not records:
        return {
            'x': np.zeros(n_par, dtype=np.float64),
            'H': np.eye(n_par, dtype=np.float64),
            'cov': np.eye(n_par, dtype=np.float64),
            's_raw': model.sp.copy(),
            'sd_rel': np.ones(n_par, dtype=np.float64),
            's_raw_valid': [True] * n_par,
            'fit_valid': True,
            'invalid_reason': None,
            'chi2': 0.0,
            'n_valid': 0,
            'cost_nom': 0.0,
            'cost_final': 0.0,
            'lm_iters': 0,
            'converged': True,
            'step_halving_accepted': 0,
            'sv_data': [0.0] * n_par,
            'step_halving_rel_diff': 0.0,
            'pred_final': np.zeros((0, N_OBS), dtype=np.float64),
            'j_raw_final': np.zeros((0, N_OBS, n_par), dtype=np.float64),
        }

    excs = np.array([r['exc'] for r in records], dtype=np.float64)
    dE = np.array([r['dE'] for r in records], dtype=np.float64)
    u_up = np.array([r['u_up'] for r in records], dtype=np.float64)
    u_lo = np.array([r['u_lo'] for r in records], dtype=np.float64)

    def eval_r(x_vec: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        pred = model.predict_at_x(excs, dE, u_up, u_lo, x_vec, px, coarse_spec_in=coarse_spec_in)
        rw, _ = _assemble_whitened(records, pred, None, var_scales)
        if not np.all(np.isfinite(rw)):
            return np.full_like(rw, np.nan), math.inf, pred
        cost = float(rw @ rw + x_vec @ x_vec)
        if not math.isfinite(cost):
            return np.full_like(rw, np.nan), math.inf, pred
        return rw, cost, pred

    x0 = np.zeros(n_par, dtype=np.float64)
    c_nom_report: float | None = None
    if x_init is None or evaluate_from_zero:
        r0, c0, pred0 = eval_r(x0)
        c_nom_report = c0
        x, rw, cost, pred_cur = x0.copy(), r0, c0, pred0
        if x_init is not None:
            xi = np.clip(np.asarray(x_init, dtype=np.float64), -X_CLIP, X_CLIP)
            ri, ci, predi = eval_r(xi)
            if not evaluate_from_zero and math.isfinite(ci):
                x, rw, cost, pred_cur = xi, ri, ci, predi
            elif math.isfinite(ci) and (not math.isfinite(cost) or ci < cost):
                x, rw, cost, pred_cur = xi, ri, ci, predi
    else:
        xi = np.clip(np.asarray(x_init, dtype=np.float64), -X_CLIP, X_CLIP)
        ri, ci, predi = eval_r(xi)
        if math.isfinite(ci):
            x, rw, cost, pred_cur = xi, ri, ci, predi
        else:
            r0, c0, pred0 = eval_r(x0)
            c_nom_report = c0
            x, rw, cost, pred_cur = x0.copy(), r0, c0, pred0

    if not len(rw):
        return _invalid_fit_payload(n_par, len(records), 0, c_nom_report, invalid_reason='no_valid_observables')

    if not math.isfinite(cost):
        return _invalid_fit_payload(
            n_par, len(records), len(rw), c_nom_report, x=x,
            invalid_reason='nonfinite_initial_residual', pred_final=pred_cur,
        )

    lam, lm_iters = 1e-2, 0
    converged = False
    fit_valid = True
    invalid_reason: str | None = None
    step_halving_accepted = 0
    y_cur = pred_cur
    use_central_iter = False
    central_iters_left = 0
    small_gain_streak = 0
    last_jac_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    for it in range(max_iters):
        if use_central_iter:
            central_iters_left -= 1
        y_cur, j_raw = model.jacobian_at_x(
            excs, dE, u_up, u_lo, x, px,
            h_fd=(1e-3 if use_central_iter else 2e-3),
            central=use_central_iter,
            y0_base=pred_cur if np.all(np.isfinite(pred_cur)) else None,
            coarse_spec_in=coarse_spec_in,
        )
        rw_cur, j_w = _assemble_whitened(records, y_cur, j_raw, var_scales)
        assert j_w is not None
        if not np.all(np.isfinite(rw_cur)):
            fit_valid, converged, invalid_reason = False, False, 'nonfinite_residual'
            break
        if not np.all(np.isfinite(j_w)):
            if not use_central_iter:
                y_cur, j_raw = model.jacobian_at_x(
                    excs, dE, u_up, u_lo, x, px, h_fd=5e-4, central=True,
                    y0_base=y_cur if np.all(np.isfinite(y_cur)) else None,
                    coarse_spec_in=coarse_spec_in,
                )
                rw_cur, j_w = _assemble_whitened(records, y_cur, j_raw, var_scales)
                assert j_w is not None
            if (not np.all(np.isfinite(rw_cur))) or (not np.all(np.isfinite(j_w))):
                fit_valid, converged, invalid_reason = False, False, 'nonfinite_jacobian'
                break
        last_jac_state = (x.copy(), y_cur, j_raw, rw_cur, j_w)
        cost = float(rw_cur @ rw_cur + x @ x)
        h_mat = j_w.T @ j_w + np.eye(n_par, dtype=np.float64)
        grad = j_w.T @ rw_cur + x
        diag_h = np.maximum(np.diag(h_mat), 1.0)
        newton_step = _solve_spd(h_mat, -grad)
        newton_norm = float(np.linalg.norm(newton_step)) if np.all(np.isfinite(newton_step)) else math.inf
        if newton_norm < step_tol or float(np.linalg.norm(grad)) < 1e-4:
            converged = True
            break

        accepted = False
        stop_early = False
        lm_iters = it + 1
        for lam_try in range(8):
            step = _solve_spd(h_mat + lam * np.diag(diag_h), -grad)
            if not np.all(np.isfinite(step)):
                lam = min(lam * 8.0, 1e6)
                continue
            best_trial = None
            alphas = (1.0, 0.5, 0.25) if lam_try == 0 else (1.0,)
            for alpha in alphas:
                x_try = np.clip(x + alpha * step, -X_CLIP, X_CLIP)
                if float(np.linalg.norm(x_try - x)) <= 1e-12:
                    continue
                r_try, c_try, p_try = eval_r(x_try)
                if math.isfinite(c_try) and c_try < cost:
                    best_trial = (x_try, r_try, c_try, p_try, alpha)
                    break
            if best_trial is not None:
                x_try, r_try, c_try, p_try, alpha = best_trial
                gain = cost - c_try
                step_norm = float(np.linalg.norm(x_try - x))
                x, rw, cost, pred_cur = x_try, r_try, c_try, p_try
                if alpha < 1.0:
                    step_halving_accepted += 1
                lam = max(lam * 0.25, 1e-8)
                accepted = True
                small_gain_streak = (small_gain_streak + 1) if (gain <= 1e-5 * max(cost, 1.0)) else 0
                if (gain <= 1e-6 * max(cost, 1.0) and step_norm < step_tol) or (
                    small_gain_streak >= 2 and step_norm < max(2.0 * step_tol, 1e-3)
                ):
                    converged = True
                elif small_gain_streak >= 2:
                    stop_early = True
                break
            lam = min(lam * 8.0, 1e6)

        if not accepted:
            if not use_central_iter and max_iters >= 10:
                use_central_iter = True
                central_iters_left = 4
                lam = 1e-3
                continue
            converged = bool(newton_norm < max(2.0 * step_tol, 1e-3) or float(np.linalg.norm(grad)) < 1e-2)
            break
        if converged or stop_early:
            break
        if use_central_iter and central_iters_left <= 0:
            converged = bool(converged or newton_norm < max(2.0 * step_tol, 1e-3))
            break

    if not fit_valid:
        return _invalid_fit_payload(
            n_par, len(records), len(rw), c_nom_report, x=x,
            lm_iters=lm_iters, step_halving_accepted=step_halving_accepted,
            invalid_reason=str(invalid_reason or 'nonfinite_fit'), pred_final=y_cur,
        )

    # Final central-difference Hessian + step-halving check (h=2e-3 vs h=1e-3 when requested; no nan_to_num masking)
    if step_halving:
        y_h1, j_raw_h1 = model.jacobian_at_x(excs, dE, u_up, u_lo, x, px, h_fd=2e-3, central=True)
        rw_f, j_w1 = _assemble_whitened(records, y_h1, j_raw_h1, var_scales)
        y_h2, j_raw_h2 = model.jacobian_at_x(excs, dE, u_up, u_lo, x, px, h_fd=1e-3, central=True, y0_base=y_h1)
        _, j_w2 = _assemble_whitened(records, y_h2, j_raw_h2, var_scales)
        assert j_w1 is not None and j_w2 is not None
        if not (np.all(np.isfinite(rw_f)) and np.all(np.isfinite(j_w1)) and np.all(np.isfinite(j_w2))):
            y_h1, j_raw_h1 = model.jacobian_at_x(excs, dE, u_up, u_lo, x, px, h_fd=1e-3, central=True)
            rw_f, j_w1 = _assemble_whitened(records, y_h1, j_raw_h1, var_scales)
            y_h2, j_raw_h2 = model.jacobian_at_x(excs, dE, u_up, u_lo, x, px, h_fd=5e-4, central=True, y0_base=y_h1)
            _, j_w2 = _assemble_whitened(records, y_h2, j_raw_h2, var_scales)
            assert j_w1 is not None and j_w2 is not None
        if not (np.all(np.isfinite(rw_f)) and np.all(np.isfinite(j_w1)) and np.all(np.isfinite(j_w2))):
            return _invalid_fit_payload(
                n_par, len(records), len(rw), c_nom_report, x=x,
                lm_iters=lm_iters, step_halving_accepted=step_halving_accepted,
                invalid_reason='nonfinite_step_halving_hessian', pred_final=y_h2, j_raw_final=j_raw_h2,
            )
        g1 = j_w1.T @ j_w1
        h1_mat = 0.5 * (g1 + g1.T) + np.eye(n_par, dtype=np.float64)
        h2_mat = j_w2.T @ j_w2 + np.eye(n_par, dtype=np.float64)
        h2_sym = 0.5 * (h2_mat + h2_mat.T)
        try:
            if float(np.linalg.eigvalsh(h1_mat)[0]) <= 0.0 or float(np.linalg.eigvalsh(h2_sym)[0]) <= 0.0:
                raise np.linalg.LinAlgError('non-spd Hessian')
            cov1 = np.linalg.inv(h1_mat)
            cov2 = np.linalg.inv(h2_mat)
            d1 = np.diag(cov1)
            d2 = np.diag(cov2)
            if not (np.all(np.isfinite(cov1)) and np.all(np.isfinite(cov2)) and np.all(d1 > 0.0) and np.all(d2 > 0.0)):
                raise np.linalg.LinAlgError('non-positive covariance diagonal')
            sd1 = np.sqrt(d1)
            sd2 = np.sqrt(d2)
            rel_diff = float(np.max(np.abs(sd2 - sd1) / sd2))
        except np.linalg.LinAlgError:
            return _invalid_fit_payload(
                n_par, len(records), len(rw), c_nom_report, x=x,
                lm_iters=lm_iters, step_halving_accepted=step_halving_accepted,
                invalid_reason='non_spd_hessian', pred_final=y_h2, j_raw_final=j_raw_h2,
            )
        h_final, j_w_final, y_final, j_raw_out = h2_sym, j_w2, y_h2, j_raw_h2
    elif last_jac_state is not None and float(np.linalg.norm(x - last_jac_state[0])) <= (
        0.05 if coarse_spec_in else max(step_tol, 1e-2)
    ):
        y_final, j_raw_out, rw_f, j_w_final = last_jac_state[1], last_jac_state[2], last_jac_state[3], last_jac_state[4]
        if not (np.all(np.isfinite(rw_f)) and np.all(np.isfinite(j_w_final))):
            return _invalid_fit_payload(
                n_par, len(records), len(rw), c_nom_report, x=x,
                lm_iters=lm_iters, step_halving_accepted=step_halving_accepted,
                invalid_reason='nonfinite_final_jacobian', pred_final=y_final, j_raw_final=j_raw_out,
            )
        h_final = j_w_final.T @ j_w_final + np.eye(n_par, dtype=np.float64)
        h_final = 0.5 * (h_final + h_final.T)
        rel_diff = 0.0
    else:
        y_h1, j_raw_h1 = model.jacobian_at_x(
            excs, dE, u_up, u_lo, x, px, h_fd=2e-3, central=False, coarse_spec_in=coarse_spec_in,
        )
        rw_f, j_w1 = _assemble_whitened(records, y_h1, j_raw_h1, var_scales)
        assert j_w1 is not None
        if not (np.all(np.isfinite(rw_f)) and np.all(np.isfinite(j_w1))):
            return _invalid_fit_payload(
                n_par, len(records), len(rw), c_nom_report, x=x,
                lm_iters=lm_iters, step_halving_accepted=step_halving_accepted,
                invalid_reason='nonfinite_final_jacobian', pred_final=y_h1, j_raw_final=j_raw_h1,
            )
        h_final = j_w1.T @ j_w1 + np.eye(n_par, dtype=np.float64)
        h_final = 0.5 * (h_final + h_final.T)
        j_w_final, y_final, j_raw_out, rel_diff = j_w1, y_h1, j_raw_h1, 0.0

    try:
        if float(np.linalg.eigvalsh(h_final)[0]) <= 0.0:
            raise np.linalg.LinAlgError('non-spd Hessian')
        cov = np.linalg.inv(h_final)
        d_fin = np.diag(cov)
        if not (np.all(np.isfinite(cov)) and np.all(d_fin > 0.0)):
            raise np.linalg.LinAlgError('non-positive covariance diagonal')
        sd_rel = np.sqrt(d_fin)
    except np.linalg.LinAlgError:
        return _invalid_fit_payload(
            n_par, len(records), len(rw), c_nom_report, x=x,
            lm_iters=lm_iters, step_halving_accepted=step_halving_accepted,
            invalid_reason='non_spd_hessian', pred_final=y_final, j_raw_final=j_raw_out,
        )
    s_raw = sd_rel * model.sp
    s_raw_valid = [bool(math.isfinite(float(v)) and float(v) > 0.0) for v in s_raw]
    sv_data = _svd_values(j_w_final, n_par)
    chi2 = float(rw_f @ rw_f)
    return {
        'x': x,
        'H': h_final,
        'cov': cov,
        's_raw': s_raw,
        'sd_rel': sd_rel,
        's_raw_valid': s_raw_valid,
        'fit_valid': bool(all(s_raw_valid)),
        'invalid_reason': None if all(s_raw_valid) else 'invalid_s_raw',
        'chi2': _finite_or_none(chi2),
        'n_valid': int(len(rw_f)),
        'cost_nom': _finite_or_none(c_nom_report),
        'cost_final': _finite_or_none(chi2 + float(x @ x)),
        'lm_iters': int(lm_iters),
        'converged': bool(converged and all(s_raw_valid)),
        'step_halving_accepted': int(step_halving_accepted),
        'sv_data': sv_data,
        'step_halving_rel_diff': _finite_or_none(rel_diff),
        'pred_final': y_final,
        'j_raw_final': j_raw_out,
    }


def _select_next_block(model: ColumnForwardModel, pool: dict[str, np.ndarray],
                       used: set[int], h_cur: np.ndarray, x_cur: np.ndarray,
                       stratum: float, px: float, criterion: str,
                       var_predictor: Any = None,
                       static_j_w: np.ndarray | None = None,
                       coarse_spec_in: bool = False) -> tuple[int, float]:
    """Pick unused candidate in ``stratum`` passing FOV clipping screen & optimizing Schur criterion."""
    candidates = [i for i in range(POOL_SIZE) if i not in used and float(pool['dE'][i]) == stratum]
    if not candidates:
        candidates = [i for i in range(POOL_SIZE) if i not in used]
    half_cam = 0.5 * CAMERA_PX * BASE_PX_M

    if static_j_w is None:
        idx_arr = np.array(candidates, dtype=int)
        y_c, max_r_c = model.predict_batch(
            pool['excs'][idx_arr], pool['dE'][idx_arr],
            pool['u_up'][idx_arr], pool['u_lo'][idx_arr],
            np.broadcast_to(x_cur[None, :], (len(candidates), len(L1_PARAMS))),
            px, coarse_spec_in=coarse_spec_in, return_max_r=True,
        )
        # Apply policy-side predicted FOV clipping screen BEFORE spending expensive Jacobian evals
        fov_ok = (
            np.all(np.isfinite(y_c), axis=1)
            & (max_r_c < half_cam - 2.0e-3)
            & (y_c[:, 0] >= px)
            & (y_c[:, 3] >= px)
        )
        screened_pos = [pos for pos, ok in enumerate(fov_ok) if ok]
        if not screened_pos:
            screened_pos = list(range(len(candidates)))

        s_idx = idx_arr[screened_pos]
        y_sel, j_raw_sel = model.jacobian_at_x(
            pool['excs'][s_idx], pool['dE'][s_idx],
            pool['u_up'][s_idx], pool['u_lo'][s_idx],
            x_cur, px, h_fd=2e-3, central=False, y0_base=y_c[screened_pos], coarse_spec_in=coarse_spec_in,
        )
        j_cand_map: dict[int, np.ndarray | None] = {int(c): None for c in candidates}
        for loc_pos, orig_pos in enumerate(screened_pos):
            c_idx = candidates[orig_pos]
            yp = y_sel[loc_pos]
            if not np.all(np.isfinite(yp)):
                continue
            r0 = max(float(yp[0]), 1e-6)
            rS = max(float(yp[3]), 1e-6)
            r_u = max(math.hypot(float(yp[6]), float(yp[7])), 1e-6)
            rU_rad = max(float(yp[8]), 1e-6)
            r_l = max(math.hypot(float(yp[9]), float(yp[10])), 1e-6)
            rL_rad = max(float(yp[11]), 1e-6)
            cov_p = _block_covariance(
                {'tot': 5e5, 'rho': r0, 'cx': 0.0, 'cy': 0.0},
                {'tot': 2.5e5, 'rho': rS},
                {'tot': 5e5, 'rho': rU_rad, 'cx': float(yp[6]), 'cy': float(yp[7])},
                {'tot': 5e5, 'rho': rL_rad, 'cx': float(yp[9]), 'cy': float(yp[10])},
            )
            v_s = None
            if var_predictor is not None:
                v_s = var_predictor.predict_block_scales(yp, float(pool['dE'][c_idx]), px, r0, rS, r_u, r_l, j_raw_sel[loc_pos])
            w_p = _whiten_block(cov_p, np.ones(N_OBS, dtype=bool), v_s)
            jw_c = w_p @ j_raw_sel[loc_pos]
            if np.all(np.isfinite(jw_c)):
                j_cand_map[int(c_idx)] = jw_c
    else:
        j_cand_map = {int(c_idx): static_j_w[c_idx] for c_idx in candidates}

    s_base = _schur_axial(h_cur)
    sgn0, ld0 = np.linalg.slogdet(s_base)
    base_d = float(ld0) if sgn0 > 0 else -1e9
    base_a = -float(np.trace(_solve_spd(s_base, np.eye(len(AXIAL_Z_INDICES)))))

    best_idx = candidates[0]
    best_key = None
    best_gain = 0.0
    for c_idx in candidates:
        jw = j_cand_map.get(int(c_idx))
        if jw is None or not np.all(np.isfinite(jw)):
            key = (-1e12, -1e12, -int(c_idx))
            gain = 0.0
        else:
            s_next = _schur_axial(h_cur + jw.T @ jw)
            sign, logdet = np.linalg.slogdet(s_next)
            if sign <= 0 or not math.isfinite(float(logdet)):
                key = (-1e12, -1e12, -int(c_idx))
                gain = 0.0
            else:
                eig_min = float(np.linalg.eigvalsh(s_next)[0])
                if criterion == 'd_optimal':
                    gain = float(logdet) - base_d
                elif criterion == 'a_optimal':
                    gain = -float(np.trace(_solve_spd(s_next, np.eye(len(AXIAL_Z_INDICES))))) - base_a
                else:
                    raise ValueError(f'unknown criterion {criterion!r}')
                key = (round(gain, 10), round(eig_min, 10), -int(c_idx))
        if best_key is None or key > best_key:
            best_key = key
            best_idx = int(c_idx)
            best_gain = float(gain)
    return best_idx, best_gain


# ---------------------------------------------------------------- clean-room prior-surrogate ML helpers
class PriorSurrogateKRR:
    """RBF Kernel Ridge warm-start trained strictly on synthetic nominal-prior 4-warmup-block trajectories."""

    def __init__(self, mean_f: np.ndarray, std_f: np.ndarray, z_train: np.ndarray,
                 y_nom_4: np.ndarray, sig_4: np.ndarray, gamma: float, dual: np.ndarray) -> None:
        self.mean_f = mean_f
        self.std_f = std_f
        self.z_train = z_train
        self.y_nom_4 = y_nom_4
        self.sig_4 = sig_4
        self.gamma = float(gamma)
        self.dual = dual

    @classmethod
    def fit_synthetic(cls, model: ColumnForwardModel, pool: dict[str, np.ndarray],
                      px: float, n_syn: int = 320) -> 'PriorSurrogateKRR':
        """Train on 260 synthetic draws and tune RBF Ridge alpha on 60 held-out synthetic draws (0 real seeds)."""
        rng = np.random.default_rng(2026121501)
        x_syn = rng.normal(0.0, 1.0, (n_syn, len(L1_PARAMS)))
        while np.any(np.abs(x_syn) > X_CLIP):
            bad = np.abs(x_syn) > X_CLIP
            x_syn[bad] = rng.normal(0.0, 1.0, int(bad.sum()))
        w_idx = np.array(WARMUP_INDICES, dtype=int)
        n_w = len(w_idx)
        excs = np.tile(pool['excs'][w_idx], (n_syn, 1))
        dE = np.tile(pool['dE'][w_idx], n_syn)
        u_u = np.tile(pool['u_up'][w_idx], (n_syn, 1))
        u_l = np.tile(pool['u_lo'][w_idx], (n_syn, 1))
        y_nom = model.predict_at_x(pool['excs'][w_idx], pool['dE'][w_idx], pool['u_up'][w_idx],
                                   pool['u_lo'][w_idx], np.zeros(len(L1_PARAMS)), px, coarse_spec_in=True)
        r0 = np.maximum(y_nom[:, 0], 1e-6)
        rS = np.maximum(y_nom[:, 3], 1e-6)
        r_u = np.maximum(np.hypot(y_nom[:, 6], y_nom[:, 7]), 1e-6)
        rU_rad = np.maximum(y_nom[:, 8], 1e-6)
        r_l = np.maximum(np.hypot(y_nom[:, 9], y_nom[:, 10]), 1e-6)
        rL_rad = np.maximum(y_nom[:, 11], 1e-6)
        sig_4 = np.column_stack([
            np.maximum(2.5e-6, 0.0016 * r0),
            np.maximum(8.0e-6, 0.0045 * rS),
            np.maximum(8.0e-6, 0.0045 * rS),
            np.maximum(6.5e-6, 0.0038 * rS),
            np.maximum(105.0e-6, 0.060 * rS),
            np.maximum(105.0e-6, 0.060 * rS),
            np.maximum(5.5e-6, np.maximum(0.0025 * rU_rad, 0.0012 * r_u)),
            np.maximum(5.5e-6, np.maximum(0.0025 * rU_rad, 0.0012 * r_u)),
            np.maximum(2.5e-6, 0.0016 * rU_rad),
            np.maximum(5.5e-6, np.maximum(0.0025 * rL_rad, 0.0012 * r_l)),
            np.maximum(5.5e-6, np.maximum(0.0025 * rL_rad, 0.0012 * r_l)),
            np.maximum(2.5e-6, 0.0016 * rL_rad),
        ]).ravel()
        y_syn = model.predict_batch(excs, dE, u_u, u_l, np.repeat(x_syn, n_w, axis=0), px, coarse_spec_in=True)
        y_syn = np.nan_to_num(y_syn, nan=0.0, posinf=0.0, neginf=0.0).reshape(n_syn, n_w * N_OBS)
        y_nom_flat = y_nom.ravel()
        feats = np.clip((y_syn - y_nom_flat[None, :]) / sig_4[None, :], -10.0, 10.0)

        n_tr = 260
        f_tr, x_tr = feats[:n_tr], x_syn[:n_tr]
        f_va, x_va = feats[n_tr:], x_syn[n_tr:]
        mean_f = f_tr.mean(axis=0)
        std_f = np.maximum(f_tr.std(axis=0), 1e-3)
        z_tr = (f_tr - mean_f) / std_f
        z_va = (f_va - mean_f) / std_f

        sq_tr = np.sum((z_tr[:, None, :] - z_tr[None, :, :]) ** 2, axis=2)
        upper = sq_tr[np.triu_indices_from(sq_tr, k=1)]
        med_d2 = max(float(np.median(upper)), 1e-3)
        sq_vt = np.sum((z_va[:, None, :] - z_tr[None, :, :]) ** 2, axis=2)

        best_mse = math.inf
        best_cfg = (1.0 / (2.0 * med_d2), 0.1)
        for g_mult in (0.5, 1.0, 2.0):
            gamma = g_mult / (2.0 * med_d2)
            k_tr = np.exp(-gamma * sq_tr)
            k_vt = np.exp(-gamma * sq_vt)
            for reg in (0.03, 0.1, 0.3):
                k_reg = k_tr.copy()
                k_reg[np.diag_indices_from(k_reg)] += reg
                dual = _solve_spd(k_reg, x_tr)
                mse = float(np.mean((k_vt @ dual - x_va) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_cfg = (gamma, reg)

        # Refit on all n_syn synthetic draws with validation-tuned hyperparameters
        mean_all = feats.mean(axis=0)
        std_all = np.maximum(feats.std(axis=0), 1e-3)
        z_all = (feats - mean_all) / std_all
        sq_all = np.sum((z_all[:, None, :] - z_all[None, :, :]) ** 2, axis=2)
        gamma_f, reg_f = best_cfg
        k_all = np.exp(-gamma_f * sq_all)
        k_all[np.diag_indices_from(k_all)] += reg_f
        dual_all = _solve_spd(k_all, x_syn)
        return cls(mean_all, std_all, z_all, y_nom_flat, sig_4, gamma_f, dual_all)

    def predict(self, warmup_records: list[dict[str, Any]]) -> np.ndarray:
        obs_vec = np.concatenate([
            np.where(r['mask'], r['y_obs'], self.y_nom_4[k * N_OBS:(k + 1) * N_OBS])
            for k, r in enumerate(warmup_records)
        ])
        feat = np.clip((obs_vec - self.y_nom_4) / self.sig_4, -10.0, 10.0)
        z = (feat - self.mean_f) / self.std_f
        d2 = np.sum((self.z_train - z[None, :]) ** 2, axis=1)
        k_vec = np.exp(-self.gamma * d2)
        return np.clip(k_vec @ self.dual, -X_CLIP, X_CLIP)


class HeteroscedasticVarianceRidge:
    """L2-regularized quadrature-discrepancy heuristic predicting coarse-vs-fine model variance multipliers."""

    def __init__(self, weights: np.ndarray) -> None:
        self.weights = weights  # shape (17,)

    @staticmethod
    def _features(yp: np.ndarray, dE: float, px: float, r0: float, rS: float,
                  r_u: float, r_l: float, j_blk: np.ndarray | None) -> np.ndarray:
        j_norms = np.linalg.norm(j_blk, axis=1) if j_blk is not None else np.zeros(N_OBS, dtype=np.float64)
        # 5 active geometry features + 12 one-hot observable indicators (0..11)
        phi = np.zeros((N_OBS, 5 + N_OBS), dtype=np.float64)
        phi[:, 0] = 1.0
        phi[:, 1] = math.log(max(max(r0, rS) / px, 0.5))
        phi[:, 2] = math.log(1.0 + max(r_u, r_l) / px)
        phi[:, 3] = abs(dE) / 20.0
        phi[:, 4] = np.clip(np.log10(np.maximum(j_norms, 1e-6) + 1e-6), -6.0, 4.0)
        for i in range(N_OBS):
            phi[i, 5 + i] = 1.0
        return phi

    @classmethod
    def fit_synthetic(cls, model: ColumnForwardModel, pool: dict[str, np.ndarray],
                      px: float, n_cols: int = 28) -> 'HeteroscedasticVarianceRidge':
        """Fit variance multipliers strictly from synthetic quadrature resolution sensitivity (coarse vs fine)."""
        rng = np.random.default_rng(2026121502)
        idx = np.array(WARMUP_INDICES + tuple(range(4, 16)), dtype=int)
        n_b = len(idx)
        y0, j0 = model.jacobian_at_x(pool['excs'][idx], pool['dE'][idx],
                                     pool['u_up'][idx], pool['u_lo'][idx], np.zeros(len(L1_PARAMS)), px)
        x_draw = np.clip(rng.normal(0.0, 0.85, (n_cols, len(L1_PARAMS))), -X_CLIP, X_CLIP)
        excs_rep = np.tile(pool['excs'][idx], (n_cols, 1))
        dE_rep = np.tile(pool['dE'][idx], n_cols)
        uu_rep = np.tile(pool['u_up'][idx], (n_cols, 1))
        ul_rep = np.tile(pool['u_lo'][idx], (n_cols, 1))
        x_rep = np.repeat(x_draw, n_b, axis=0)

        y_fine = model.predict_batch(excs_rep, dE_rep, uu_rep, ul_rep, x_rep, px, coarse_spec_in=False).reshape(n_cols, n_b, N_OBS)
        y_coarse = model.predict_batch(excs_rep, dE_rep, uu_rep, ul_rep, x_rep, px, coarse_spec_in=True).reshape(n_cols, n_b, N_OBS)

        phi_rows: list[np.ndarray] = []
        target_rows: list[np.ndarray] = []
        for k in range(n_b):
            yp = y0[k]
            r0 = max(float(yp[0]), 1e-6)
            rS = max(float(yp[3]), 1e-6)
            ru = max(math.hypot(float(yp[6]), float(yp[7])), 1e-6)
            rUr = max(float(yp[8]), 1e-6)
            rl = max(math.hypot(float(yp[9]), float(yp[10])), 1e-6)
            rLr = max(float(yp[11]), 1e-6)
            sig = np.array([
                max(2.5e-6, 0.0016 * r0),
                max(8.0e-6, 0.0045 * rS),
                max(8.0e-6, 0.0045 * rS),
                max(6.5e-6, 0.0038 * rS),
                max(105.0e-6, 0.060 * rS),
                max(105.0e-6, 0.060 * rS),
                max(5.5e-6, 0.0025 * rUr, 0.0012 * ru),
                max(5.5e-6, 0.0025 * rUr, 0.0012 * ru),
                max(2.5e-6, 0.0016 * rUr),
                max(5.5e-6, 0.0025 * rLr, 0.0012 * rl),
                max(5.5e-6, 0.0025 * rLr, 0.0012 * rl),
                max(2.5e-6, 0.0016 * rLr),
            ], dtype=np.float64)
            phi_k = cls._features(yp, float(pool['dE'][idx[k]]), px, r0, rS, ru, rl, j0[k])
            disc_diff = np.abs(y_fine[:, k, :] - y_coarse[:, k, :]) / sig[None, :]
            med_err = np.array([
                float(np.median(disc_diff[np.isfinite(disc_diff[:, obs]), obs]))
                if np.any(np.isfinite(disc_diff[:, obs])) else 1.0
                for obs in range(N_OBS)
            ], dtype=np.float64)
            ratio_var = np.clip(0.85 + 0.65 * (med_err ** 2), 0.85, 2.20)
            phi_rows.append(phi_k)
            target_rows.append(np.log(ratio_var))
        phi_all = np.vstack(phi_rows)
        y_all = np.concatenate(target_rows)
        w = _solve_spd(phi_all.T @ phi_all + 12.0 * np.eye(phi_all.shape[1]), phi_all.T @ y_all)
        return cls(w)

    def predict_block_scales(self, yp: np.ndarray, dE: float, px: float, r0: float, rS: float,
                             r_u: float, r_l: float, j_blk: np.ndarray | None,
                             edge: float = 0.0, dratio: float = 0.0) -> np.ndarray:
        phi = self._features(yp, dE, px, r0, rS, r_u, r_l, j_blk)
        base = np.clip(np.exp(phi @ self.weights), 0.85, 2.20)
        scale_mult = 1.0
        if edge >= 5e-4:
            scale_mult *= min(1.8, 1.0 + 100.0 * float(edge))
        if abs(dratio) >= 0.03:
            scale_mult *= min(1.8, 1.0 + 10.0 * abs(float(dratio)))
        return np.clip(base * scale_mult, 0.80, 2.50)


# ---------------------------------------------------------------- diagnostics & arm execution engines
def _attach_diagnostics(env: Any, arm: str, model: ColumnForwardModel, fit: dict[str, Any],
                        records: list[dict[str, Any]],
                        var_scales: list[np.ndarray] | None = None) -> None:
    fit_valid = bool(fit.get('fit_valid', True))
    h_raw = np.asarray(fit['H'], dtype=np.float64)
    cov_raw = np.asarray(fit['cov'], dtype=np.float64)
    h_mat = np.nan_to_num(h_raw, nan=0.0, posinf=0.0, neginf=0.0)
    schur_s = _schur_axial(h_mat)
    sign, logdet_s = np.linalg.slogdet(schur_s)
    eig_s = np.linalg.eigvalsh(schur_s)
    s_inv = _solve_spd(schur_s, np.eye(len(AXIAL_Z_INDICES)))

    idx_map = {p: i for i, p in enumerate(L1_PARAMS)}
    i_u_z = idx_map[('image_deflector_upper', 'z_mm')]
    i_u_g = idx_map[('image_deflector_upper', 'gain_mT_per_unit')]
    i_d_z = idx_map[('diffraction_lens', 'z_mm')]

    def corr(i: int, j: int) -> float | None:
        if not fit_valid:
            return None
        vi, vj, vij = float(cov_raw[i, i]), float(cov_raw[j, j]), float(cov_raw[i, j])
        if not (math.isfinite(vi) and math.isfinite(vj) and math.isfinite(vij) and vi > 0.0 and vj > 0.0):
            return None
        return _finite_or_none(vij / math.sqrt(max(vi * vj, 1e-24)))

    n_par = len(L1_PARAMS)
    s_raw_arr = np.asarray(fit.get('s_raw', np.full(n_par, np.nan)), dtype=np.float64)
    s_raw_valid_seq = list(
        fit.get('s_raw_valid', [bool(fit_valid and math.isfinite(float(v)) and float(v) > 0.0) for v in s_raw_arr])
    )
    s_raw_valid_map = {f'{el}.{par}': bool(ok) for (el, par), ok in zip(L1_PARAMS, s_raw_valid_seq)}
    sd_rel = np.asarray(fit.get('sd_rel', np.full(n_par, np.nan)), dtype=np.float64)
    ref_ident: dict[str, str] = {}
    label_counts = {'well': 0, 'coarse': 0, 'not': 0}
    for ((el, par), u), s_ok in zip(zip(L1_PARAMS, sd_rel), s_raw_valid_seq):
        u_f = float(u)
        if (not fit_valid) or (not s_ok) or (not math.isfinite(u_f)):
            lbl = 'not'
        elif u_f < 0.10:
            lbl = 'well'
        elif u_f < 0.50:
            lbl = 'coarse'
        else:
            lbl = 'not'
        ref_ident[f'{el}.{par}'] = lbl
        label_counts[lbl] += 1

    chi2_val = _finite_or_none(fit.get('chi2'))
    n_valid = int(fit.get('n_valid', 0))
    chi2_per_valid = _finite_or_none(chi2_val / max(n_valid, 1)) if chi2_val is not None else None
    mean_e = (
        sum(float(r['electrons_sum']) for r in records) / max(4 * len(records), 1)
        if records else 0.0
    )

    pred_final = fit.get('pred_final')
    block_records: list[dict[str, Any]] = []
    if records and pred_final is not None and len(pred_final) == len(records):
        for k, r in enumerate(records):
            v_s = None if var_scales is None else var_scales[k]
            w_blk = r['W'] if (v_s is None and 'W' in r) else _whiten_block(r['cov'], r['mask'], v_s)
            yp = pred_final[k]
            valid_idx = np.flatnonzero(r['mask'])
            if len(valid_idx) > 0 and np.all(np.isfinite(yp[valid_idx])):
                diff = (yp - r['y_obs'])[valid_idx]
                rw = w_blk @ (yp - r['y_obs'])
                rms_um = _finite_or_none(math.sqrt(float(np.mean(diff * diff))) * 1e6) or 0.0
                chi2_b = _finite_or_none(float(rw @ rw)) or 0.0
            else:
                rms_um = 0.0
                chi2_b = 0.0
            edge_max = max(float(r['m0']['edge']), float(r['m_u']['edge']),
                           float(r['m_l']['edge']), float(r['mi']['edge']))
            r_u_mm = math.hypot(float(r['m_u']['cx']) - float(r['m0']['cx']),
                                float(r['m_u']['cy']) - float(r['m0']['cy'])) * 1e3
            r_l_mm = math.hypot(float(r['m_l']['cx']) - float(r['m0']['cx']),
                                float(r['m_l']['cy']) - float(r['m0']['cy'])) * 1e3
            block_records.append({
                'pool_idx': int(r['pool_idx']),
                'ht_offset_V': float(r['dE']),
                'exc': [float(v) for v in r['exc']],
                'upper_deflector_drive': float(math.hypot(float(r['u_up'][0]), float(r['u_up'][1]))),
                'lower_deflector_drive': float(math.hypot(float(r['u_lo'][0]), float(r['u_lo'][1]))),
                'predicted_information_gain': _finite_or_none(r.get('gain_hint', 0.0)) or 0.0,
                'rho0_mm': float(r['m0']['rho']) * 1e3,
                'rhoS_mm': float(r['mi']['rho']) * 1e3,
                'r_u_mm': float(r_u_mm),
                'r_l_mm': float(r_l_mm),
                'abs_dratio': float(abs(r['ratio'] - r['t_m'])),
                'n_valid': int(len(valid_idx)),
                'low_count': int(r['low_count_frames']),
                'edge_max': float(edge_max),
                'residual_rms_um': float(rms_um),
                'chi2_block': float(chi2_b),
            })

    env.report(
        arm=arm,
        n_blocks=len(records),
        chosen_pool_indices=[int(r['pool_idx']) for r in records],
        n_valid=n_valid,
        n_possible=int(len(records) * N_OBS),
        n_clipped_frames=sum(int(r['clipped_frames']) for r in records),
        n_low_count_frames=sum(int(r['low_count_frames']) for r in records),
        mean_electrons_per_frame=_finite_or_none(mean_e),
        fit_valid=fit_valid,
        invalid_reason=fit.get('invalid_reason'),
        s_raw_valid=s_raw_valid_map,
        chi2=chi2_val,
        chi2_per_valid=chi2_per_valid,
        cost_nominal=_finite_or_none(fit.get('cost_nom')),
        cost_final=_finite_or_none(fit.get('cost_final')),
        lm_iters=int(fit.get('lm_iters', 0)),
        converged=bool(fit.get('converged', False)),
        step_halving_accepted=int(fit.get('step_halving_accepted', 0)),
        step_halving_rel_diff=_finite_or_none(fit.get('step_halving_rel_diff')),
        logdet_S=float(logdet_s) if fit_valid and sign > 0 and math.isfinite(float(logdet_s)) else 0.0,
        tr_S_inv=_finite_or_none(np.trace(s_inv)) if fit_valid else None,
        lambda_min_S=_finite_or_none(eig_s[0]) if fit_valid else None,
        sv_data=[_finite_or_none(v) for v in fit.get('sv_data', [])],
        ref_identifiability=ref_ident,
        ref_ident_counts=label_counts,
        s_raw=[_finite_or_none(v) if s_ok else None for v, s_ok in zip(s_raw_arr, s_raw_valid_seq)],
        upper_defl_diff_lens_profile={
            'corr_upper_z_gain': corr(i_u_z, i_u_g),
            'corr_upper_z_diff_z': corr(i_u_z, i_d_z),
            'upper_defl_z_proj_sens': (
                _finite_or_none(math.sqrt(max(float(schur_s[4, 4]), 0.0)))
                if fit_valid and math.isfinite(float(schur_s[4, 4])) else None
            ),
            'diff_lens_z_proj_sens': (
                _finite_or_none(math.sqrt(max(float(schur_s[0, 0]), 0.0)))
                if fit_valid and math.isfinite(float(schur_s[0, 0])) else None
            ),
            'upper_defl_z_s_raw_mm': _finite_or_none(s_raw_arr[i_u_z]) if s_raw_valid_seq[i_u_z] else None,
            'diff_lens_z_s_raw_mm': _finite_or_none(s_raw_arr[i_d_z]) if s_raw_valid_seq[i_d_z] else None,
        },
        block_records=block_records,
    )


def _init_policy_state(env: Any) -> tuple[ColumnForwardModel, dict[str, np.ndarray], float, float, int]:
    summary = env.first_observation['summary']
    px = BASE_PX_M * DEFAULT_BINNING
    exposure_s = float(summary.get('exposure_s', DEFAULT_EXPOSURE_S))
    n_blocks = min(BUDGET_BLOCKS, max(0, int(summary['remaining_acquisitions']) // 4))
    with env.timed('design_s'):
        model = ColumnForwardModel(summary['nominal_geometry'], summary['parameter_scales'], px=px)
        pool = build_candidate_pool(model, px=px) if n_blocks > 0 else {}
    return model, pool, px, exposure_s, n_blocks


# ---------------------------------------------------------------- 7 Frozen Candidate Arms (study_card_2_4.json)
def nominal_design(env: Any) -> dict[str, dict[str, list[float]]]:
    """Arm 1 (``no_iteration``, baseline): submit nominal Titan geometry and prior 1-sigma with 0 acquisitions."""
    summary = env.first_observation['summary']
    scales = summary['parameter_scales']
    nominal = summary['nominal_geometry']
    out: dict[str, dict[str, list[float]]] = {}
    s_raw_valid: dict[str, bool] = {}
    for el, par in L1_PARAMS:
        val = ColumnForwardModel._nominal_scalar(nominal, el, par)
        out.setdefault(el, {})[par] = [float(val), float(scales[el][par])]
        s_raw_valid[f'{el}.{par}'] = True
    env.report(
        arm='nominal_design', n_blocks=0, chosen_pool_indices=[], fit_valid=True,
        s_raw_valid=s_raw_valid, converged=True, block_records=[],
    )
    return out


def linear_one_step(env: Any) -> dict[str, dict[str, list[float]]]:
    """Arm 2 (``no_iteration``, B-5 simple baseline): single linearized step at J0 over fixed sweep."""
    model, pool, px, exposure_s, n_blocks = _init_policy_state(env)
    records = [acquire_block(env, model, pool, idx, px, exposure_s=exposure_s) for idx in range(n_blocks)]
    with env.timed('solve_s'):
        n_par = len(L1_PARAMS)
        if not records:
            fit = _fit_from_records(model, records, px)
            _attach_diagnostics(env, 'linear_one_step', model, fit, records)
            env.report(linear_pred_finite=True)
            return model.vector_to_estimates(fit['x'], fit['s_raw'], fit_valid=fit['fit_valid'])
        excs = np.array([r['exc'] for r in records], dtype=np.float64)
        dE = np.array([r['dE'] for r in records], dtype=np.float64)
        u_up = np.array([r['u_up'] for r in records], dtype=np.float64)
        u_lo = np.array([r['u_lo'] for r in records], dtype=np.float64)
        y0, j_raw = model.jacobian_at_x(excs, dE, u_up, u_lo, np.zeros(n_par), px, h_fd=2e-3, central=False)
        r0, j_w = _assemble_whitened(records, y0, j_raw)
        assert j_w is not None
        r0_finite = bool(len(r0) > 0 and np.all(np.isfinite(r0)))
        j_finite = bool(len(r0) > 0 and np.all(np.isfinite(j_w)))
        if not (r0_finite and j_finite):
            fit = _invalid_fit_payload(
                n_par, len(records), int(len(r0)), _finite_or_none(float(r0 @ r0) if r0_finite else None),
                invalid_reason='nonfinite_linear_jacobian_or_residual', pred_final=y0, j_raw_final=j_raw,
            )
            _attach_diagnostics(env, 'linear_one_step', model, fit, records)
            env.report(linear_pred_finite=False)
            return model.vector_to_estimates(fit['x'], fit['s_raw'], fit_valid=False)
        h0 = j_w.T @ j_w + np.eye(n_par, dtype=np.float64)
        x_lin = np.clip(_solve_spd(h0, -(j_w.T @ r0)), -X_CLIP, X_CLIP)
        y_lin = model.predict_at_x(excs, dE, u_up, u_lo, x_lin, px)
        r_lin, _ = _assemble_whitened(records, y_lin, None)
        r_lin_finite = bool(len(r_lin) > 0 and np.all(np.isfinite(r_lin)))
        cost_nom = float(r0 @ r0)
        if not r_lin_finite:
            fit = _invalid_fit_payload(
                n_par, len(records), int(len(r_lin)), cost_nom, x=x_lin, lm_iters=1,
                invalid_reason='nonfinite_linear_prediction', pred_final=y_lin, j_raw_final=j_raw,
            )
            _attach_diagnostics(env, 'linear_one_step', model, fit, records)
            env.report(linear_pred_finite=False)
            return model.vector_to_estimates(fit['x'], fit['s_raw'], fit_valid=False)
        chi2_lin = float(r_lin @ r_lin)
        cost_final = float(chi2_lin + float(x_lin @ x_lin))
        cov = np.linalg.inv(h0)
        diag_cov = np.diag(cov)
        if not (np.all(np.isfinite(cov)) and np.all(diag_cov > 0.0)):
            fit = _invalid_fit_payload(
                n_par, len(records), int(len(r_lin)), cost_nom, x=x_lin, lm_iters=1,
                invalid_reason='non_spd_linear_hessian', pred_final=y_lin, j_raw_final=j_raw,
            )
            _attach_diagnostics(env, 'linear_one_step', model, fit, records)
            env.report(linear_pred_finite=False)
            return model.vector_to_estimates(fit['x'], fit['s_raw'], fit_valid=False)
        sd_rel = np.sqrt(diag_cov)
        s_raw = sd_rel * model.sp
        fit = {
            'x': x_lin,
            'H': h0,
            'cov': cov,
            's_raw': s_raw,
            'sd_rel': sd_rel,
            's_raw_valid': [bool(math.isfinite(float(v)) and float(v) > 0.0) for v in s_raw],
            'fit_valid': True,
            'invalid_reason': None,
            'chi2': _finite_or_none(chi2_lin),
            'n_valid': int(len(r_lin)),
            'cost_nom': _finite_or_none(cost_nom),
            'cost_final': _finite_or_none(cost_final),
            'lm_iters': 1,
            'converged': True,
            'step_halving_accepted': 0,
            'sv_data': _svd_values(j_w, n_par),
            'step_halving_rel_diff': 0.0,
            'pred_final': y_lin,
        }
        _attach_diagnostics(env, 'linear_one_step', model, fit, records)
        env.report(linear_pred_finite=True)
    return model.vector_to_estimates(fit['x'], fit['s_raw'], fit_valid=fit['fit_valid'])


def gauss_newton_fixed_sweep(env: Any) -> dict[str, dict[str, list[float]]]:
    """Arm 3 (``fixed_probes``, primary B-5 comparator): fixed 28-block Halton sweep + regularized LM-GN."""
    model, pool, px, exposure_s, n_blocks = _init_policy_state(env)
    records = [acquire_block(env, model, pool, idx, px, exposure_s=exposure_s) for idx in range(n_blocks)]
    with env.timed('solve_s'):
        fit = _fit_from_records(model, records, px, max_iters=30, step_halving=True)
        _attach_diagnostics(env, 'gauss_newton_fixed_sweep', model, fit, records)
    return model.vector_to_estimates(fit['x'], fit['s_raw'], fit_valid=fit['fit_valid'])


def gauss_newton_static_fisher_order(env: Any) -> dict[str, dict[str, list[float]]]:
    """Arm 4 (``fixed_probes``, feedback-isolation control): offline nominal D-optimal ordering before any image."""
    model, pool, px, exposure_s, n_blocks = _init_policy_state(env)
    if n_blocks == 0:
        with env.timed('solve_s'):
            fit = _fit_from_records(model, [], px)
            _attach_diagnostics(env, 'gauss_newton_static_fisher_order', model, fit, [])
        return model.vector_to_estimates(fit['x'], fit['s_raw'], fit_valid=fit['fit_valid'])
    with env.timed('design_s'):
        n_par = len(L1_PARAMS)
        y0, j_raw = model.jacobian_at_x(
            pool['excs'], pool['dE'], pool['u_up'], pool['u_lo'], np.zeros(n_par), px, h_fd=2e-3, central=False,
        )
        static_j_w = np.full((POOL_SIZE, N_OBS, n_par), np.nan, dtype=np.float64)
        for c in range(POOL_SIZE):
            yp = y0[c]
            if not np.all(np.isfinite(yp)) or not np.all(np.isfinite(j_raw[c])):
                continue
            r0 = max(float(yp[0]), 1e-6)
            rS = max(float(yp[3]), 1e-6)
            rU = max(float(yp[8]), 1e-6)
            rL = max(float(yp[11]), 1e-6)
            cov_p = _block_covariance(
                {'tot': 5e5, 'rho': r0, 'cx': 0.0, 'cy': 0.0},
                {'tot': 2.5e5, 'rho': rS},
                {'tot': 5e5, 'rho': rU, 'cx': float(yp[6]), 'cy': float(yp[7])},
                {'tot': 5e5, 'rho': rL, 'cx': float(yp[9]), 'cy': float(yp[10])},
            )
            jw_c = _whiten_block(cov_p, np.ones(N_OBS, dtype=bool)) @ j_raw[c]
            if np.all(np.isfinite(jw_c)):
                static_j_w[c] = jw_c
        order = list(WARMUP_INDICES[:min(len(WARMUP_INDICES), n_blocks)])
        gains = [0.0] * len(order)
        used = set(order)
        h_cur = np.eye(n_par, dtype=np.float64)
        for i in order:
            if np.all(np.isfinite(static_j_w[i])):
                h_cur = h_cur + static_j_w[i].T @ static_j_w[i]
        for step in range(len(order), n_blocks):
            stratum = HT_STRATA[step % 3]
            nxt, gain = _select_next_block(model, pool, used, h_cur, np.zeros(n_par), stratum, px,
                                           'd_optimal', static_j_w=static_j_w)
            order.append(nxt)
            gains.append(gain)
            used.add(nxt)
            if np.all(np.isfinite(static_j_w[nxt])):
                h_cur = h_cur + static_j_w[nxt].T @ static_j_w[nxt]

    records = [acquire_block(env, model, pool, idx, px, exposure_s=exposure_s, gain_hint=g)
               for idx, g in zip(order, gains)]
    with env.timed('solve_s'):
        fit = _fit_from_records(model, records, px, max_iters=30, step_halving=True)
        _attach_diagnostics(env, 'gauss_newton_static_fisher_order', model, fit, records)
    return model.vector_to_estimates(fit['x'], fit['s_raw'], fit_valid=fit['fit_valid'])


def _run_active_fisher(env: Any, arm: str, criterion: str) -> dict[str, dict[str, list[float]]]:
    model, pool, px, exposure_s, n_blocks = _init_policy_state(env)
    n_warmup = min(len(WARMUP_INDICES), n_blocks)
    records = [acquire_block(env, model, pool, idx, px, exposure_s=exposure_s) for idx in WARMUP_INDICES[:n_warmup]]
    used = {r['pool_idx'] for r in records}
    if not records:
        with env.timed('solve_s'):
            fit_final = _fit_from_records(model, records, px)
            _attach_diagnostics(env, arm, model, fit_final, records)
        return model.vector_to_estimates(fit_final['x'], fit_final['s_raw'], fit_valid=fit_final['fit_valid'])
    x_warm = np.zeros(len(L1_PARAMS), dtype=np.float64)
    for step in range(n_warmup, n_blocks):
        stratum = HT_STRATA[step % 3]
        with env.timed('design_s'):
            fit_cur = _fit_from_records(
                model, records, px, x_init=x_warm,
                max_iters=(4 if step == n_warmup else (2 if step < n_warmup + 4 else 1)),
                step_halving=False, evaluate_from_zero=(step == n_warmup), step_tol=5e-3, coarse_spec_in=True,
            )
            x_warm = fit_cur['x']
            nxt, gain = _select_next_block(
                model, pool, used, fit_cur['H'], x_warm, stratum, px, criterion, coarse_spec_in=True,
            )
            used.add(nxt)
        records.append(acquire_block(env, model, pool, nxt, px, exposure_s=exposure_s, gain_hint=gain))

    with env.timed('solve_s'):
        # Final from-scratch LM-GN from x0=0 per protocol S3.1 (identical init across fixed/static/active)
        fit_final = _fit_from_records(model, records, px, x_init=None, max_iters=30, step_halving=True)
        _attach_diagnostics(env, arm, model, fit_final, records)
    return model.vector_to_estimates(fit_final['x'], fit_final['s_raw'], fit_valid=fit_final['fit_valid'])


def gauss_newton_active_d_optimal(env: Any) -> dict[str, dict[str, list[float]]]:
    """Arm 5 (``active_probes``): online Schur D-optimal sequential block design + final from-scratch LM-GN."""
    return _run_active_fisher(env, 'gauss_newton_active_d_optimal', 'd_optimal')


def gauss_newton_active_a_optimal(env: Any) -> dict[str, dict[str, list[float]]]:
    """Arm 6 (``active_probes``): online Schur A-optimal sequential block design (``min tr(S^-1)``) + final LM-GN."""
    return _run_active_fisher(env, 'gauss_newton_active_a_optimal', 'a_optimal')


def hybrid_gn_ml_residual(env: Any) -> dict[str, dict[str, list[float]]]:
    """Arm 7 (``hybrid_ml``): Clean-room PriorSurrogateKRR warm-start + heteroscedastic Ridge + A-optimal GN."""
    model, pool, px, exposure_s, n_blocks = _init_policy_state(env)
    n_warmup = min(len(WARMUP_INDICES), n_blocks)
    if not n_warmup:
        with env.timed('solve_s'):
            fit_final = _fit_from_records(model, [], px)
            _attach_diagnostics(env, 'hybrid_gn_ml_residual', model, fit_final, [])
            env.report(
                krr_warmstart_selected=False,
                krr_pred_finite=False,
                krr_cost_vs_nom={'krr': None, 'nom': None},
                hetero_scale_quantiles=[],
            )
        return model.vector_to_estimates(fit_final['x'], fit_final['s_raw'], fit_valid=fit_final['fit_valid'])

    with env.timed('design_s'):
        krr = PriorSurrogateKRR.fit_synthetic(model, pool, px)
        var_ridge = HeteroscedasticVarianceRidge.fit_synthetic(model, pool, px)

    records = [acquire_block(env, model, pool, idx, px, exposure_s=exposure_s) for idx in WARMUP_INDICES[:n_warmup]]
    used = {r['pool_idx'] for r in records}

    yp_cache: list[tuple[np.ndarray, np.ndarray]] = []

    def block_scales(rec_list: list[dict[str, Any]], x_vec: np.ndarray, *, incremental_j: bool = False) -> list[np.ndarray]:
        if incremental_j:
            if len(yp_cache) < len(rec_list):
                tail = rec_list[len(yp_cache):]
                excs_t = np.array([r['exc'] for r in tail], dtype=np.float64)
                dE_t = np.array([r['dE'] for r in tail], dtype=np.float64)
                uu_t = np.array([r['u_up'] for r in tail], dtype=np.float64)
                ul_t = np.array([r['u_lo'] for r in tail], dtype=np.float64)
                y_t, j_t = model.jacobian_at_x(
                    excs_t, dE_t, uu_t, ul_t, x_vec, px, h_fd=2e-3, central=False, coarse_spec_in=True,
                )
                for row_idx in range(len(tail)):
                    yp_cache.append((y_t[row_idx], j_t[row_idx]))
            pairs = yp_cache[:len(rec_list)]
        else:
            excs = np.array([r['exc'] for r in rec_list], dtype=np.float64)
            dE = np.array([r['dE'] for r in rec_list], dtype=np.float64)
            u_up = np.array([r['u_up'] for r in rec_list], dtype=np.float64)
            u_lo = np.array([r['u_lo'] for r in rec_list], dtype=np.float64)
            y_p, j_p = model.jacobian_at_x(excs, dE, u_up, u_lo, x_vec, px, h_fd=2e-3, central=False)
            pairs = [(y_p[k], j_p[k]) for k in range(len(rec_list))]
        scales: list[np.ndarray] = []
        for r, (yp, jp) in zip(rec_list, pairs):
            r0 = max(float(r['m0']['rho']), 1e-6)
            rS = max(float(r['mi']['rho']), 1e-6)
            ru = max(math.hypot(float(r['m_u']['cx']) - float(r['m0']['cx']),
                                float(r['m_u']['cy']) - float(r['m0']['cy'])), 1e-6)
            rl = max(math.hypot(float(r['m_l']['cx']) - float(r['m0']['cx']),
                                float(r['m_l']['cy']) - float(r['m0']['cy'])), 1e-6)
            edge = max(float(r['m0']['edge']), float(r['mi']['edge']),
                       float(r['m_u']['edge']), float(r['m_l']['edge']))
            scales.append(var_ridge.predict_block_scales(
                yp, float(r['dE']), px, r0, rS, ru, rl, jp,
                edge=edge, dratio=float(r['ratio'] - r['t_m']),
            ))
        return scales

    with env.timed('design_s'):
        x_krr = krr.predict(records) if len(records) == len(WARMUP_INDICES) else np.zeros(len(L1_PARAMS))
        excs_w = np.array([r['exc'] for r in records], dtype=np.float64)
        dE_w = np.array([r['dE'] for r in records], dtype=np.float64)
        uu_w = np.array([r['u_up'] for r in records], dtype=np.float64)
        ul_w = np.array([r['u_lo'] for r in records], dtype=np.float64)
        r_nom_w, _ = _assemble_whitened(
            records, model.predict_at_x(excs_w, dE_w, uu_w, ul_w, np.zeros(len(L1_PARAMS)), px), None,
        )
        r_krr_w, _ = _assemble_whitened(
            records, model.predict_at_x(excs_w, dE_w, uu_w, ul_w, x_krr, px), None,
        )
        c_nom_w = float(r_nom_w @ r_nom_w) if np.all(np.isfinite(r_nom_w)) else math.inf
        c_krr_w = float(r_krr_w @ r_krr_w + x_krr @ x_krr) if np.all(np.isfinite(r_krr_w)) else math.inf
        krr_pred_finite = bool(math.isfinite(c_krr_w))
        krr_selected = bool(krr_pred_finite and (not math.isfinite(c_nom_w) or c_krr_w < c_nom_w))
        x_warm = x_krr.copy() if krr_selected else np.zeros(len(L1_PARAMS), dtype=np.float64)

    for step in range(n_warmup, n_blocks):
        stratum = HT_STRATA[step % 3]
        with env.timed('design_s'):
            scales_cur = block_scales(records, x_warm, incremental_j=True)
            fit_cur = _fit_from_records(
                model, records, px, x_init=x_warm,
                max_iters=(4 if step == n_warmup else (2 if step < n_warmup + 4 else 1)),
                var_scales=scales_cur, step_halving=False,
                evaluate_from_zero=(step == n_warmup), step_tol=5e-3, coarse_spec_in=True,
            )
            x_warm = fit_cur['x']
            nxt, gain = _select_next_block(
                model, pool, used, fit_cur['H'], x_warm, stratum, px, 'a_optimal',
                var_predictor=var_ridge, coarse_spec_in=True,
            )
            used.add(nxt)
        records.append(acquire_block(env, model, pool, nxt, px, exposure_s=exposure_s, gain_hint=gain))

    with env.timed('solve_s'):
        scales_final = block_scales(records, x_warm, incremental_j=False)
        fit_warm = _fit_from_records(
            model, records, px, x_init=x_warm, max_iters=30,
            var_scales=scales_final, step_halving=False, evaluate_from_zero=True,
        )
        chi2_w_v = (
            float(fit_warm['chi2']) / max(int(fit_warm['n_valid']), 1)
            if fit_warm['chi2'] is not None else math.inf
        )
        if (not fit_warm.get('fit_valid', True)) or (not fit_warm['converged']) or (chi2_w_v > 1.5):
            fit_zero = _fit_from_records(
                model, records, px, x_init=None, max_iters=30,
                var_scales=scales_final, step_halving=False, evaluate_from_zero=True,
            )
            cw = fit_warm['cost_final'] if (fit_warm.get('fit_valid', True) and fit_warm['cost_final'] is not None) else math.inf
            cz = fit_zero['cost_final'] if (fit_zero.get('fit_valid', True) and fit_zero['cost_final'] is not None) else math.inf
            fit_winner = fit_warm if cw <= cz else fit_zero
        else:
            fit_winner = fit_warm
        if not fit_winner.get('fit_valid', True):
            fit_final = fit_winner
        else:
            fit_final = _fit_from_records(
                model, records, px, x_init=fit_winner['x'], max_iters=2,
                var_scales=scales_final, step_halving=True, evaluate_from_zero=False,
            )
            fit_final['lm_iters'] = int(fit_winner['lm_iters']) + int(fit_final['lm_iters'])
            fit_final['step_halving_accepted'] = (
                int(fit_winner['step_halving_accepted']) + int(fit_final['step_halving_accepted'])
            )
            fit_final['fit_valid'] = bool(fit_winner.get('fit_valid', True) and fit_final.get('fit_valid', True))
            fit_final['converged'] = bool(fit_final['fit_valid'] and (fit_winner['converged'] or fit_final['converged']))
            fit_final['cost_nom'] = fit_winner['cost_nom']
        all_scales = np.concatenate(scales_final)
        _attach_diagnostics(env, 'hybrid_gn_ml_residual', model, fit_final, records, var_scales=scales_final)
        env.report(
            krr_warmstart_selected=krr_selected,
            krr_pred_finite=krr_pred_finite,
            krr_cost_vs_nom={'krr': _finite_or_none(c_krr_w), 'nom': _finite_or_none(c_nom_w)},
            hetero_scale_quantiles=[_finite_or_none(v) for v in np.quantile(all_scales, [0.0, 0.25, 0.5, 0.75, 1.0])],
        )
    return model.vector_to_estimates(fit_final['x'], fit_final['s_raw'], fit_valid=fit_final['fit_valid'])


ARMS = (
    'nominal_design',
    'linear_one_step',
    'gauss_newton_fixed_sweep',
    'gauss_newton_static_fisher_order',
    'gauss_newton_active_d_optimal',
    'gauss_newton_active_a_optimal',
    'hybrid_gn_ml_residual',
)
