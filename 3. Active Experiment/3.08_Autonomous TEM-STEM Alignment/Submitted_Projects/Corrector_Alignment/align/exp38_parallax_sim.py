# exp38: does a 4D-STEM scan (parallax, as exp37 on the real Themis) measure the fine terms under a finite
# source, where the Ronchigram fits plateau (exp35/36: 1 of 12 draws aligned at 1 A, 0 of 12 at 2 A)?
# Forward model: coherent Ronchigrams on a 64x64 scan (film rolled 5 grid px = 0.97 A per step), then the
# Gaussian source applied as a blur of the 4D data along the scan axes. That is exact, not an approximation:
# an incoherent source is an incoherent sum over probe positions, and moving the probe is moving the film.
# Each detector bin (8x8 px) gives a 64x64 virtual BF image; its shift is grad W(theta), fit as in exp37
# except the scan frame is the specimen frame here, so no rotation search.
# usage: python align/exp38_parallax_sim.py SRCS NDRAWS
import sys; sys.path.insert(0, "align")
import numpy as np, torch, ronchsim as R, draws, measure as M
import ronchsim_torch as RT, xcorr
from scipy.ndimage import gaussian_filter, fourier_shift
from scipy.stats import norm
import os
DC1 = float(os.environ.get("DC1", 0))  # energy-spread sd in A
ROUNDS = int(os.environ.get("ROUNDS", 2))  # fine rounds per episode

R.N = RT.N = 2048
ap, dx = R.geometry(45)
NS, ST, BIN = 64, 5, 8      # scan positions per side, grid px per step, detector binning
STEP = ST * dx
D = 30                      # nm deliberate defocus while scanning


def film(rng, corr=3.0, rms=0.45):
    """Random phase film with ~corr A features: the twin's 0.75 A film is finer than the 0.97 A scan step
    and its virtual images alias (first try: a 30 nm defocus read back as 11.3 nm)."""
    a = gaussian_filter(rng.random((R.N, R.N)) - 0.5, corr / dx, mode="wrap")
    a -= a.mean()
    return a * rms / np.sqrt((a**2).mean())


def scan4d(ab, phase, pos=None):
    """(NS, NS, 32, 32) coherent binned 4D data: probe fixed, film rolled by (i, j) * ST grid px, or by
    pos(i, j) grid px (rounded) to model drift and scan distortion."""
    g = RT._grid(45)
    c = RT._chi(g["tx"], g["ty"], ab)
    probe = torch.fft.ifft2(g["A"] * torch.polar(torch.ones_like(c), -torch.remainder(c, 2 * np.pi)).to(torch.complex64))
    obj = RT._obj(phase)
    out = np.zeros((NS, NS, 256 // BIN, 256 // BIN), np.float32)
    for i in range(NS):
        for j in range(NS):
            o = torch.roll(obj, (i * ST, j * ST) if pos is None else tuple(int(round(v)) for v in pos(i, j)), (0, 1))
            I = torch.fft.fft2(probe * o).abs().square().reshape(-1)
            det = (sum(w * I[k] for k, w in zip(g["idx"], g["wts"])) * g["mask"]).reshape(256 // BIN, BIN, 256 // BIN, BIN)
            out[i, j] = det.sum((1, 3)).cpu().numpy()
    return out


RAD = 24  # correlation search radius, scan px; run.py lowers it for coarser, smaller scans


def raw(d4, sign):
    """Shift (x, y) in A of each detector bin's virtual image, its angle theta, and its match height."""
    nb = d4.shape[2]
    t = (np.arange(nb) + 0.5) / nb * 2 - 1
    tx, ty = np.meshgrid(t * ap * 1.08, t * ap * 1.08)
    sel = np.hypot(tx, ty) < 0.85 * ap
    order = np.argsort(np.hypot(tx, ty)[sel])
    V = d4[:, :, sel].transpose(2, 0, 1)[order].astype(float)
    V = np.array([v - gaussian_filter(v, 10) for v in V])
    th = np.column_stack([tx[sel][order], ty[sel][order]])
    sh, q, _ = xcorr.shifts(V, RAD)
    # scan axes: rows are y, cols are x; sign fixed once from a known C1 (see __main__)
    return sign * sh[:, ::-1] * STEP, th, np.clip(q, 0, None)


def fit_c(s, th, q, general=False):
    """Coefficients from shifts s (n, 2) in A. general=True replaces C1/A1 by a free 2x2 linear map
    (returned as L) for the scan calibration in exp41."""
    G = M.grad(th[:, 0], th[:, 1]); n = len(th)
    if general:
        lin = np.zeros((2 * n, 4)); lin[:n, 0] = th[:, 0]; lin[:n, 1] = th[:, 1]; lin[n:, 2] = th[:, 0]; lin[n:, 3] = th[:, 1]
        A = np.hstack([lin, np.vstack([G[0][:, 3:], G[1][:, 3:]])])
    else:
        A = np.vstack([G[0], G[1]])
    A = np.hstack([A, np.r_[np.ones(n), np.zeros(n)][:, None], np.r_[np.zeros(n), np.ones(n)][:, None]])
    b = np.concatenate([s[:, 0], s[:, 1]])
    w = np.sqrt(np.concatenate([q, q]))
    c, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
    return c[:4].reshape(2, 2) if general else c[:10]


def measure(d4, sign):
    s, th, q = raw(d4, sign)
    return fit_c(s, th, q), float(np.median(q))


def episode(k, src, sign, dose=None, rounds=2):
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = film(rng)
    nrng = np.random.default_rng(7000 + k)
    # fine-stage test: start from a tenth of the drawn aberrations (E ~ 10-25, what the probe-shift coarse
    # stage hands over under a 1-2 A source in exp36); a 62 A scan cannot hold the shifts of a raw draw
    knob = -0.9 * hid; Es = [R.phase_error(M.to_ab(hid + knob))]
    for _ in range(rounds):
        ab = dict(M.to_ab(hid + knob)); ab["C1"] += D
        if DC1 > 0:
            # energy spread: an incoherent mean over defocus, 8 offsets at the Gaussian's quantiles (sd DC1 in A,
            # as R.ronch_pc's dC1 in exp26, which put the Ronchigram loop at 6/12 for 0 A source, 25 A spread)
            offs = DC1 / 10 * norm.ppf((np.arange(8) + 0.5) / 8)
            d4 = np.mean([scan4d(dict(ab, C1=ab["C1"] + o), ph) for o in offs], 0)
        else:
            d4 = scan4d(ab, ph)
        if src > 0:
            d4 = gaussian_filter(d4, (src / STEP, src / STEP, 0, 0), mode="nearest")
        if dose:
            d4 = nrng.poisson(d4 / d4.mean() * dose).astype(np.float32)
        c, q = measure(d4, sign)
        c[0] -= D * 10
        knob = knob - c
        Es.append(R.phase_error(M.to_ab(hid + knob)))
    return Es, q


if __name__ == "__main__":
    srcs = [float(s) for s in sys.argv[1].split(",")]
    nd = int(sys.argv[2])
    dose = float(sys.argv[3]) if len(sys.argv) > 3 else None
    # sign of the scan-to-shift map: a pure 30 nm defocus must read back as +300 A
    ph0 = film(np.random.default_rng(1))
    c, _ = measure(scan4d(dict(M.to_ab(np.zeros(10)), C1=D), ph0), 1)
    sign = 1 if c[0] > 0 else -1
    print(f"calibration: C1 reads {c[0] / 10:.2f} nm for {D} nm, sign {sign}", flush=True)
    for src in srcs:
        res = [episode(k, src, sign, dose, ROUNDS) for k in range(nd)]
        E = np.array([r[0] for r in res])
        print(f"src {src} dC1 {DC1} dose {dose}: median E per round {np.round(np.median(E, 0), 2).tolist()}  final {np.round(E[:, -1], 2).tolist()}  "
              f"aligned(E<=2.6) {int((E[:, -1] <= 2.6).sum())}/{nd}  median q {np.median([r[1] for r in res]):.2f}", flush=True)
