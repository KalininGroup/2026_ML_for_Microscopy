import numpy as np
from scipy.optimize import minimize


def wavelength_A(kv):
    """Relativistic electron wavelength in Å for accelerating voltage in kV."""
    V = kv * 1e3
    return 12.2643 / np.sqrt(V + 0.97845e-6 * V ** 2)


def _grid(shape, pixel_A):
    ky = np.fft.fftshift(np.fft.fftfreq(shape[0], pixel_A))
    kx = np.fft.fftshift(np.fft.fftfreq(shape[1], pixel_A))
    KX, KY = np.meshgrid(kx, ky)
    return np.hypot(KX, KY), np.arctan2(KY, KX)


def _model(p, k, phi, lam, cs_A, w):
    """Squared CTF. p = (defocus, a_cos, a_sin) in Å."""
    df = p[0] + p[1] * np.cos(2 * phi) + p[2] * np.sin(2 * phi)
    chi = np.pi * lam * df * k ** 2 + 0.5 * np.pi * cs_A * lam ** 3 * k ** 4
    return np.sin(chi + np.arcsin(w)) ** 2


def fit_ctf(img, pixel_A, kv, cs_mm, w=0.07, band=(0.08, 0.45), n_refine=5):
    """Fit defocus and astigmatism to the power spectrum of one image.

    band is the fitted spatial-frequency range in 1/Å.
    Returns defocus (nm), astigmatism (nm), angle (deg), a fit score and
    the gap to the runner-up solution (small gap = ambiguous fit).
    """
    img = np.asarray(img, dtype=float)
    win = np.outer(np.hanning(img.shape[0]), np.hanning(img.shape[1]))
    ps = np.fft.fftshift(np.abs(np.fft.fft2((img - img.mean()) * win)) ** 2)

    k, phi = _grid(ps.shape, pixel_A)
    m = (k > band[0]) & (k < band[1])

    y = np.log(ps[m] + 1e-12)
    y -= np.polyval(np.polyfit(k[m], y, 3), k[m])   # crude background removal
    y = (y - y.mean()) / y.std()

    lam = wavelength_A(kv)
    cs_A = cs_mm * 1e7

    def loss(p):
        c = _model(p, k[m], phi[m], lam, cs_A, w)
        return -np.mean(y * (c - c.mean()) / (c.std() + 1e-12))

    starts = [
        (d, a * np.cos(t), a * np.sin(t))
        for d in np.arange(-1600, -100, 25)
        for a in (0, 100, 200)
        for t in (np.linspace(0, 2 * np.pi, 8, endpoint=False) if a else [0])
    ]
    starts.sort(key=loss)

    fits = sorted(
        (minimize(loss, s, method="Nelder-Mead") for s in starts[:n_refine]),
        key=lambda r: r.fun,
    )

    df, a_cos, a_sin = fits[0].x
    return {
        "defocus_nm": df / 10,
        "astigmatism_nm": 2 * np.hypot(a_cos, a_sin) / 10,
        "angle_deg": np.degrees(0.5 * np.arctan2(a_sin, a_cos)) % 180,
        "score": -fits[0].fun,
        "runner_up_gap": (fits[1].fun - fits[0].fun) if len(fits) > 1 else np.nan,
    }