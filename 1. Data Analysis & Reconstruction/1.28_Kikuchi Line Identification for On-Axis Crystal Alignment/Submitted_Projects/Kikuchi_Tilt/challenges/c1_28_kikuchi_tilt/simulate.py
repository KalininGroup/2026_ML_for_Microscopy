"""Known case: Kikuchi patterns of GaAs near [110] calculated by multislice with thermal motion, at tilts we choose. It shares no code or
assumption with bands.py (which only looks for straight bright strips). Needs abtem (atomic potentials). python simulate.py PROCESSES NUMBER SEED [THICKNESS_NM [LEAST_TILT MOST_TILT]] -> outputs/1.28/sim_SEED.npz
With a thickness the crystal is also turned by a random angle around the beam in every pattern (a harder case than the default: 100 nm, not turned). The tilts are 0 to 4.5 degrees unless two limits are given."""
import sys
import numpy as np, ase, abtem
from scipy.fft import fft2, ifft2
from scipy.ndimage import map_coordinates, gaussian_filter

KV, A0, REP, N, U, THICK = 300e3, 5.653, (7, 5), 576, .085, 1000.        # volts, cell (A), supercell, pixels, thermal rms per axis (A), thickness (A)
SEMI, SCALE = 24.456e-3, 21.5                                      # probe semi-angle from the metadata (rad), camera pixels per degree
LAM = 12.2643 / np.sqrt(KV * (1 + .978476e-6 * KV)); CX, CY = A0 / 2 ** .5, A0; BEAM = np.array([259., 256.])


def layers(rng, pool=40):
    """Transmission functions of the two atomic layers of the [110] cell, with fresh thermal displacements in each copy."""
    b = [[(.0, .0, "Ga"), (.0, .25, "As")], [(.5, .5, "Ga"), (.5, .75, "As")]]; out = []
    L = (REP[0] * CX, REP[1] * CY)
    for lay in b:
        T = []
        for _ in range(pool):
            p = np.array([((i + x) * CX, (j + y) * CY, 1.) for i in range(REP[0]) for j in range(REP[1]) for x, y, _ in lay]); p[:, :2] += rng.normal(0, U, (len(p), 2)); s = [e for _ in range(REP[0] * REP[1]) for *_, e in lay]
            a = ase.Atoms(s, p, cell=(*L, 2.), pbc=True); v = abtem.Potential(a, gpts=(N, N), slice_thickness=2., projection="infinite", parametrization="kirkland").build(lazy=False).array.sum(0); T.append(np.exp(1j * SIG * v).astype(np.complex64))
        out.append(T)
    return out, L


def pattern(T, L, tilt, rng, runs):
    """Mean diffraction intensity; tilt (rad, x and y) of the crystal against the beam."""
    kx, ky = np.fft.fftfreq(N, L[0] / N)[:, None], np.fft.fftfreq(N, L[1] / N)[None]; k2 = kx ** 2 + ky ** 2; dz = CX / 2; cut = np.sqrt(k2) < N / 2 / max(L) * 2 / 3
    prop = (np.exp(-1j * np.pi * LAM * dz * k2 + 2j * np.pi * dz * (kx * np.tan(tilt[0]) + ky * np.tan(tilt[1]))) * cut).astype(np.complex64); I = np.zeros((N, N))
    for _ in range(runs):
        x0, y0 = rng.random(2) * (CX, CY); w = ifft2((np.sqrt(k2) * LAM < SEMI) * np.exp(-2j * np.pi * (kx * x0 + ky * y0))).astype(np.complex64)
        for k in range(int(THICK / dz)): t = T[k % 2][rng.integers(len(T[0]))]; w = ifft2(fft2(w * t) * prop)
        I += np.abs(fft2(w)) ** 2
    return np.fft.fftshift(I) / runs


def camera(I, L, beam, turn=0., size=512):
    """The pattern on the camera grid, x to the right and y down, beam at the given pixel, turned around the beam by an angle in radians."""
    y, x = np.indices((size, size)); u, v = x - beam[0], y - beam[1]; x, y = beam[0] + np.cos(turn) * u + np.sin(turn) * v, beam[1] - np.sin(turn) * u + np.cos(turn) * v; q = lambda p, l: np.tan(np.radians(p / SCALE)) / LAM * l + N / 2
    return map_coordinates(gaussian_filter(I, .8), [q(x - beam[0], L[0]), q(y - beam[1], L[1])], order=1)


def start(seed):
    """Once per process: the thermal copies of the crystal."""
    global SIG, T, L
    from abtem.core.energy import energy2sigma
    SIG = energy2sigma(KV); T, L = layers(np.random.default_rng(seed))


def one(job):
    tilt, runs, seed, turn = *job[:3], (job[3] if len(job) > 3 else 0.); c, s = np.cos(turn), np.sin(turn); own = np.array([c * tilt[0] + s * tilt[1], -s * tilt[0] + c * tilt[1]])      # tilt along the axes of the crystal
    return camera(pattern(T, L, np.radians(own), np.random.default_rng(seed), runs), L, BEAM, turn).astype(np.float32)


if __name__ == "__main__":
    from multiprocessing import Pool
    procs, n, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); lo, hi = (float(v) for v in sys.argv[5:7]) if len(sys.argv) > 6 else (0., 4.5); r, a = np.sqrt(lo ** 2 + (hi ** 2 - lo ** 2) * rng.random(n)), rng.random(n) * 2 * np.pi; tilts = np.c_[r * np.cos(a), r * np.sin(a)]
    turn = np.zeros(n)
    if len(sys.argv) > 4: THICK = float(sys.argv[4]) * 10; turn = rng.random(n) * np.pi
    with Pool(procs, start, (seed,)) as P: I = P.map(one, [(t, 12, (seed, k), a) for k, (t, a) in enumerate(zip(tilts, turn))], chunksize=1)
    np.savez("../../outputs/1.28/sim_%d.npz" % seed, img=np.array(I), tilt=tilts, beam=BEAM, turn=turn); print("SIM DONE", len(I))
