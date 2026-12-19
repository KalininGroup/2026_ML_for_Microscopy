"""Height calibration of WaveMode curves (Gunstheimer et al., Small 2025, doi 10.1002/smll.202507640, Eq. 2-4).
The force needs no correction: F = k * (deflection - free wave). The tip HEIGHT does: the free wave is a photothermal bending,
whose optical-lever signal is not the tip displacement. The calibrated free position is P(t) = a * fw(t - tau): an amplitude factor a
and a time shift tau, which Nanosurf measures on a hard surface (contact slope must be -1, no hysteresis). Tip height = P + x.
Our files store a = 1.0 and tau = 0.0 (the defaults), so we estimate both from the stiffest pixels of the maps themselves:
in contact, x(t) = c - rho * fw(theta - phi) is fitted per pixel (linear least squares on fw and its phase derivative);
on a rigid surface rho = a and phi = the instrument phase. Angles in degrees of the 612-sample period (1 sample = 0.588 deg)."""
import json, os, numpy as np

WIN = (255, 355)        # samples used for the in-contact fit: +-50 samples around the turning point of the free wave


def dtheta(fw):
    """derivative of the periodic free wave with respect to the phase angle (rad)"""
    F = np.fft.rfft(fw); return np.fft.irfft(1j * np.arange(len(F)) * F, len(fw))


def shifted(fw, phi_deg):
    """fw(theta - phi): the free wave delayed by phi degrees (exact, by Fourier shift)"""
    F = np.fft.rfft(fw); return np.fft.irfft(F * np.exp(-1j * np.arange(len(F)) * np.radians(phi_deg)), len(fw))


def harmonic(xc, fw, win=WIN):
    """per-pixel fit x = c - rho * fw(theta - phi) on the window. Returns rho, phi (deg; negative = x peaks BEFORE the free-wave minimum), rms residual (nm)."""
    a, b = win; fw = np.asarray(fw, np.float64)
    B = np.stack([np.ones(b - a), fw[a:b], dtheta(fw)[a:b]], 1); P = np.linalg.pinv(B)
    seg = xc[:, a:b].astype(np.float64); co = seg @ P.T; res = seg - co @ B.T
    p, q = -co[:, 1], co[:, 2]
    return np.hypot(p, q) * np.sign(p), np.degrees(np.arctan2(q, p)), res.std(1)


def position(fw, cal):
    """calibrated free tip position P = a * fw(theta - phi_ref), nm"""
    return (cal['a'] * shifted(np.asarray(fw, np.float64), cal['phi'])).astype(np.float32)


def stiffness(rho, phi, k, cal):
    """complex sample stiffness K* = k R / (1 - R), R = (rho / a) exp(i (phi_ref - phi)). Returns slope r = rho / a (1 = rigid),
    storage stiffness (N/m, nan when the contact is rigid within 3 %), loss tangent (apparent: instrument phase removed, adhesion hysteresis is not)."""
    r = rho / cal['a']; R = r * np.exp(1j * np.radians(cal['phi'] - phi))
    K = k * R / np.where(np.abs(1 - R) < 0.03, np.nan, 1 - R)
    return r, K.real, K.imag / K.real


def estimate(m, feat, step=4):
    """a and phi from the stiffest pixels of one map (every step-th row and column).
    Reference pixels: rho within 3 % of the 99.5th percentile. 'plateau' = share of such pixels; a real hard reference needs a large flat area."""
    rho, phi, rms = [], [], []
    for r in range(0, m.npix, step):
        d, x, fw = feat.to_x(m.rows(r, r + 1)[0][::step], m); xc, _ = feat.corrected(x)
        o = harmonic(xc, fw); rho.append(o[0]); phi.append(o[1]); rms.append(o[2])
    rho, phi, rms = np.concatenate(rho), np.concatenate(phi), np.concatenate(rms)
    top = np.percentile(rho, 99.5); ref = (rho > 0.97 * top) & (rho <= top)
    return dict(a=float(np.median(rho[ref])), phi=float(np.median(phi[ref])), a_iqr=[float(v) for v in np.percentile(rho[ref], [25, 75])],
                phi_iqr=[float(v) for v in np.percentile(phi[ref], [25, 75])], plateau=float(ref.mean()), rms=float(np.median(rms[ref])),
                rho_median=float(np.median(rho)), phi_median=float(np.median(phi)))


def load(out, fi):
    """calibration used for file fi: its own if it has a hard plateau, otherwise the mean of the files that have one (same probe). Written by calibrate.py."""
    return json.load(open(os.path.join(out, 'calib.json')))['use'][fi]


IDENTITY = dict(a=1.0, phi=0.0)     # what the files store (wavemode_free_wave_amplitude_correction = 1, wavemode_free_wave_phase_delay = 0)
