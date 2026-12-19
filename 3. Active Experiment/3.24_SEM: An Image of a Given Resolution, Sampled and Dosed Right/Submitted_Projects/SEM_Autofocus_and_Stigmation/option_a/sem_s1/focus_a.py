"""Focus and stigmation from relative Gaussian transfer through focus."""
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares

from sem_s1.analytical.model import polar_spectrum

UM = 1e-6
NM = 1e-9


def acquire(scope, centre, offsets_um, pitch_nm):
    scope.set_pixel(pitch_nm * NM, scope.tool["focus_width_px"])
    return [(scope.set_wd(centre + offset * UM), scope.grab()) for offset in offsets_um]


class InsufficientFocusSignal(RuntimeError):
    """Spectra do not contain three independent directional constraints."""


def measure(scope, centre, offsets_um, pitch_nm, alpha):
    """WD, residual astigmatism and covariance from frames at known WD offsets; alpha (rad) from the
    profile (Scope.alpha: alpha_vs_current table, calibrated from images by sem_s1.calibrate_edmore).
    A weak spectrum is retried once at a slower scan and twice the pixel size."""
    rate = scope.tool["gaussian_focus"]["scan_rate"]
    for scan_rate, pitch in ((rate, pitch_nm), (min(rate + 2, 15), 2 * pitch_nm)):
        scope.scan_rate(scan_rate)
        frames = acquire(scope, centre, offsets_um, pitch)
        try:
            return fit_gaussian(frames, centre, scope.get("AP_PIXEL_SIZE"), alpha)
        except InsufficientFocusSignal:
            if pitch != pitch_nm:
                raise


def fit_gaussian(frames, centre, pitch, alpha):
    """Fit WD and physical residual astigmatism (all in metres).

    Taking log power ratios cancels both the unknown specimen spectrum and
    constant blur. The variance difference of two Gaussian probes is linear
    in focus and directional astigmatism for a fixed stigmator setting.
    """
    spectra = [polar_spectrum(im, kmin=0.035, kmax=0.26, n_k=20, n_phi=12)
               for _, im in frames]
    _, _, frequency, phi, counts = spectra[0]
    spatial_factor = -(np.pi * alpha * UM * frequency[:, None] / pitch)**2
    directions = np.broadcast_to(
        np.stack((-np.ones_like(phi), np.cos(2 * phi), np.sin(2 * phi)), axis=-1),
        (*counts.shape, 3),
    )
    matrices, responses = [], []
    for i, j in combinations(range(len(frames)), 2):
        zi, zj = ((frames[k][0] - centre) / UM for k in (i, j))
        pi, ni, *_ = spectra[i]
        pj, nj, *_ = spectra[j]
        good = (pi > 2 * ni) & (pj > 2 * nj) & (counts >= 3)
        if zi == zj or not good.any():
            continue
        factor = np.broadcast_to(spatial_factor * (zj - zi), counts.shape)[good]
        weights = np.sqrt(counts[good]) / (1 + ni / pi[good] + nj / pj[good])
        matrices.append(directions[good] * (2 * factor * weights)[:, None])
        responses.append((np.log(pj[good] / pi[good]) - factor * (zj + zi)) * weights)
    if not matrices:
        raise InsufficientFocusSignal("Insufficient signal in the through-focus spectra")
    matrix, response = np.concatenate(matrices), np.concatenate(responses)
    guess, _, rank, _ = np.linalg.lstsq(matrix, response, rcond=None)
    if rank < 3:
        raise InsufficientFocusSignal("Insufficient directional signal in the through-focus spectra")
    fit = least_squares(lambda x: matrix @ x - response, guess,
                        loss="soft_l1", f_scale=1.5)
    wd, ax, ay = fit.x * UM
    # Pair ratios share spectra. Treat this local covariance as a fit diagnostic.
    covariance = np.linalg.pinv(fit.jac.T @ fit.jac) * (
        UM**2 * 2 * fit.cost / max(len(response) - 3, 1)
    )
    return centre + wd, np.array([ax, ay]), covariance


def fit_alpha(frames, centre, pitch):
    """Convergence semi-angle (rad), WD and astigmatism from frames at three or more KNOWN WD offsets.

    The log power ratio of two frames is alpha^2 G (zj^2 - zi^2) + 2 alpha^2 G (zj - zi) (-w + a(phi)),
    G = -(pi k / pitch)^2: linear in (alpha^2, alpha^2 w, alpha^2 ax, alpha^2 ay). The known offsets fix
    the scale, so alpha is measured from the images (calibration of the alpha(current) table).
    """
    spectra = [polar_spectrum(im, kmin=0.035, kmax=0.26, n_k=20, n_phi=12) for _, im in frames]
    _, _, frequency, phi, counts = spectra[0]
    g = -(np.pi * UM * frequency[:, None] / pitch) ** 2
    rows, resp = [], []
    for i, j in combinations(range(len(frames)), 2):
        zi, zj = ((frames[k][0] - centre) / UM for k in (i, j))
        pi, ni, *_ = spectra[i]
        pj, nj, *_ = spectra[j]
        good = (pi > 2 * ni) & (pj > 2 * nj) & (counts >= 3)
        if zi == zj or not good.any():
            continue
        G = np.broadcast_to(g, counts.shape)[good]
        cphi = np.broadcast_to(np.cos(2 * phi), counts.shape)[good]
        sphi = np.broadcast_to(np.sin(2 * phi), counts.shape)[good]
        wts = np.sqrt(counts[good]) / (1 + ni / pi[good] + nj / pj[good])
        d = 2 * G * (zj - zi)
        rows.append(np.stack((G * (zj * zj - zi * zi), -d, d * cphi, d * sphi), axis=-1) * wts[:, None])
        resp.append(np.log(pj[good] / pi[good]) * wts)
    if not rows:
        raise InsufficientFocusSignal("Insufficient signal for the alpha fit")
    A, y = np.concatenate(rows), np.concatenate(resp)
    q = least_squares(lambda x: A @ x - y, np.linalg.lstsq(A, y, rcond=None)[0], loss="soft_l1", f_scale=1.5).x
    if q[0] <= 0:
        raise InsufficientFocusSignal("Non-physical alpha fit")
    return float(np.sqrt(q[0])), centre + q[1] / q[0] * UM, np.array(q[2:]) / q[0] * UM
