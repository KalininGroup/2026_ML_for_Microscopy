"""Offline part of the zone-axis crystals of the 17 specimens: scattering matrix of one period along the beam.

In the basis of the beams of the projected lattice, U(tilt) = product over the planes of a period of (free flight with the
tilt's phase) x (plane phase grating), with the tilt's mean phase taken out. Stored are the Taylor coefficients of U in the two
tilts (mrad) up to third order. They come from automatic differentiation in Taylor mode: every factor is carried as a truncated
power series, so the derivatives are exact, without finite differences. The generator adds the series up for the tilts it needs
and applies the result repeatedly to the incident beam; it propagates nothing through atoms."""
import math
import sys
import numpy as np
from mlm3 import hrtem_desc  # noqa: F401  puts the twin on the path
from tem_twin3 import multiscale as ms
from tem_twin3.atomistic import SliceCell
from tem_twin3.crystal import fe, sigma_per_VA, wavelength_A

KV, ORDER = 300.0, 3
TERMS = [(a, n - a) for n in range(ORDER + 1) for a in range(n, -1, -1)]
lam, out = wavelength_A(KV) / 10, {}


def phase(g, c):
    """Series of the diagonal exp(2 pi i c g.tilt), tilt in mrad."""
    x, y = (2j * math.pi * c * 1e-3 * g[:, k] for k in (0, 1))
    return {(a, b): x ** a * y ** b / (math.factorial(a) * math.factorial(b)) for a, b in TERMS}


def times(d, U, left):
    """Product of a diagonal series d and a matrix series U (diagonal on the left or on the right)."""
    R = {}
    for p, v in d.items():
        for q, M in U.items():
            k = (p[0] + q[0], p[1] + q[1])
            if sum(k) <= ORDER:
                T = v[:, None] * M if left else M * v[None, :]
                R[k] = R[k] + T if k in R else T
    return R


for mat, zone in (("SrTiO3", (0, 0, 1)), ("Si", (1, 1, 0)), ("Si", (0, 0, 1))):
    sc = SliceCell(ms.material(mat).structure, list(zone))
    n1, n2 = sc.grid(0.1)
    q = np.linalg.norm(sc.q, axis=1)
    kmax = (2 / 3) * min(n1 // 2 * q[0], n2 // 2 * q[1]) * 10
    h = np.stack(np.meshgrid(np.arange(-n1 // 2 + 1, n1 // 2), np.arange(-n2 // 2 + 1, n2 // 2)), -1).reshape(-1, 2)
    g = h @ sc.q * 10
    kp = np.hypot(g[:, 0], g[:, 1])
    o = np.argsort(kp, kind="stable")
    o = o[kp[o] <= kmax]
    h, g, kp = h[o], g[o], kp[o]
    T = np.fft.fft2(np.exp(1j * sigma_per_VA(KV) * sc.slice_potentials(n1, n2))) / (n1 * n2)
    i, j = (h[:, None, 0] - h[None, :, 0]) % n1, (h[:, None, 1] - h[None, :, 1]) % n2
    dz, L = sc.dz / 10, sc.L / 10
    which = np.minimum((sc.pos[:, 2] / sc.dz).astype(int), sc.nslice - 1)
    w = np.array([sc.occ[a] * float(fe(sc.el[a], 0.0)) for a in range(len(which))])
    f = float(np.sum(w * which) / np.sum(w) / sc.nslice)                    # mean depth of the planes (fraction of a period)
    free = np.exp(-1j * np.pi * lam * dz * kp ** 2)
    flight = {k: free * v for k, v in phase(g, dz).items()}
    U = times(phase(g, -f * L), {(0, 0): T[0][i, j]}, False)
    for t in T[1:]:
        M = t[i, j]
        U = {k: M @ v for k, v in times(flight, U, True).items()}
    U = times({k: free * v for k, v in phase(g, dz - (1 - f) * L).items()}, U, True)
    k = mat + "_" + "".join(map(str, zone))
    out.update({k + "_g": np.c_[g, np.zeros(len(g))], k + "_f": f})
    for (a, b), c in U.items():
        s = float(max(abs(c.real).max(), abs(c.imag).max()))
        if a + b and s < 1e-12:                                             # this lattice does not depend on the tilt
            continue
        if a + b < 2:
            out["%s_T%d%d" % (k, a, b)] = c.astype(np.complex64)
        else:                                                               # small terms: half precision is enough
            out["%s_T%d%d" % (k, a, b)], out["%s_S%d%d" % (k, a, b)] = (np.stack([c.real, c.imag]) / s).astype(np.float16), s
    print(k, "beams", len(g), "planes", sc.nslice, "terms", sum(v.startswith(k + "_T") for v in out), flush=True)
np.savez(sys.argv[1], **out)
