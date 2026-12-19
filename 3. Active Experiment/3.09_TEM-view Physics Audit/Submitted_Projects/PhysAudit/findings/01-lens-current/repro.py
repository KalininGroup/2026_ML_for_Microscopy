"""Standalone black-box replay. Pass --write to regenerate data.json and figure.png."""
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage, signal

HERE = Path(__file__).resolve().parent
vendor = HERE.parents[1] / "data/vendor"
kit = Path(os.environ.get("TEMVIEW_KIT", vendor / "TEM-view-hackathon-2026/kit"))
if kit.is_dir():
    sys.path.insert(0, str(kit))
if (vendor / "TEM-view").is_dir():
    os.environ.setdefault("TEMVIEW_ROOT", str(vendor / "TEM-view"))
with redirect_stdout(sys.stderr):
    import temview_kit as tk


def save(rows):
    print(json.dumps(rows, indent=2, allow_nan=False))
    if "--write" not in sys.argv or "--check-fix" in sys.argv:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (HERE / "data.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    fig, (ax, right) = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    ax.grid(alpha=.2)
    plot(ax, rows)
    panel(right, rows)
    ax.legend(frameon=False)
    fig.savefig(HERE / "figure.png", dpi=180)


H = 6.62607015e-34; M0 = 9.1093837015e-31; E_CHARGE = 1.602176634e-19; C_LIGHT = 2.99792458e8


def power_spectrum(image: np.ndarray, window: bool = True) -> np.ndarray:
    """|FFT|^2 of the mean-subtracted image (Hann-windowed), zero frequency at the array centre."""
    a = np.asarray(image, dtype=float)
    a = a - a.mean()
    if window:
        a = a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    return np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2


def radial_average(arr2d: np.ndarray, dk: float, center=None, nbins: int | None = None):
    """Azimuthal average of a centred 2-D array. Returns (k, mean) with k = radius_px * dk (bin centres)."""
    ny, nx = arr2d.shape
    cy, cx = (ny // 2, nx // 2) if center is None else center
    y, x = np.indices(arr2d.shape)
    r = np.hypot(y - cy, x - cx)
    nb = nbins or int(min(ny, nx) // 2)
    edges = np.linspace(0, nb, nb + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < nb)
    s = np.bincount(idx[ok], weights=arr2d.ravel()[ok], minlength=nb)
    c = np.bincount(idx[ok], minlength=nb)
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return 0.5 * (edges[1:] + edges[:-1]) * dk, mean


def radial_power_spectrum(image: np.ndarray, pixel_A: float):
    """(k [1/Å], radially averaged power) of a square image with real-space pixel ``pixel_A``."""
    ps = power_spectrum(image)
    n = min(image.shape)
    return radial_average(ps, 1.0 / (n * pixel_A))


def nyquist_k(pixel_A: float) -> float:
    return 1.0 / (2.0 * pixel_A)


def _detrend_log(k: np.ndarray, p: np.ndarray, frac: float = 0.15) -> np.ndarray:
    """log(p) minus a broad running baseline (removes object spectrum and envelope, keeps ring modulation)."""
    lp = np.log(np.clip(p, np.nanmax(p) * 1e-30, None))
    w = max(5, int(len(k) * frac) | 1)
    base = ndimage.uniform_filter1d(ndimage.maximum_filter1d(lp, w), w)
    return lp - base


def envelope_log_ratio(image: np.ndarray, ref_image: np.ndarray, pixel_A: float, k_min: float, k_max: float,
                       basis: np.ndarray | None = None, basis_fn=None):
    """Fit ln[PS(image)/PS(ref)](k) = c0 - c1 * b(k) over [k_min, k_max].

    Object spectrum, CTF oscillation and all envelopes common to both acquisitions cancel in the ratio, so c1
    isolates the *difference* of one damping term. With b(k) = pi^2 lam^2 k^4 (temporal envelope, rms
    convention) c1 = delta^2 - delta_ref^2 [Å^2]. Bins near CTF zeros are down-weighted by ref power.
    Returns dict(c0, c1, c1_err, k, log_ratio, weight).
    """
    k, p = radial_power_spectrum(image, pixel_A)
    _, pr = radial_power_spectrum(ref_image, pixel_A)
    sel = (k >= k_min) & (k <= min(k_max, nyquist_k(pixel_A))) & (p > 0) & (pr > 0)
    k, p, pr = k[sel], p[sel], pr[sel]
    b = basis_fn(k) if basis_fn is not None else (basis[sel] if basis is not None else k**4)
    y = np.log(p / pr)
    det = np.exp(_detrend_log(k, pr))  # ~1 at ring maxima, ~0 near zeros
    w = det**2
    A = np.vstack([np.ones_like(b), -b]).T
    AtW = A.T * w
    coef = np.linalg.solve(AtW @ A, AtW @ y)
    resid = y - A @ coef
    dof = max(1, len(y) - 2)
    cov = float(np.sum(w * resid**2) / dof) * np.linalg.inv(AtW @ A)
    return {"c0": float(coef[0]), "c1": float(coef[1]), "c1_err": float(math.sqrt(max(cov[1, 1], 0))),
            "k": k, "log_ratio": y, "weight": w}


def wavelength_A(kV: float) -> float:
    """Relativistic electron wavelength (Å)."""
    V = kV * 1e3
    p = math.sqrt(2 * M0 * E_CHARGE * V * (1 + E_CHARGE * V / (2 * M0 * C_LIGHT**2)))
    return H / p * 1e10


def plot(ax, rows):
    for kv, color in zip([80, 200, 300], ["#167769", "#285493", "#c94823"]):
        pts = [p for p in rows if p["kV"] == kv and p["ppm"]]
        ax.plot([p["ppm"] for p in pts], [p["excess_A2"] for p in pts], "o-", color=color, label=f"{kv} kV")
        ax.scatter([p["ppm"] for p in pts], [p["alternative_A2"] for p in pts], color=color, marker="x", s=95)
    ax.axhline(0, color="black", ls="--", label="Matched prediction")
    ax.set(xlabel="RMS current instability (ppm)", ylabel="Excess focal variance (Å²)",
           title="A   Image fits (●) vs extra-factor model (×)")


def panel(ax, rows):
    # The companion file is generated independently by campaign/check_multislice.py.
    check = json.loads((HERE / "graphene.json").read_text())
    values = [check["matched_ratio"], check["exported_ratio"]]
    ax.barh([1, 0], values, height=.54, color=["#167769", "#c94823"])
    for y, v in zip([1, 0], values):
        ax.text(v-.03, y, f"{v:.3f}", va="center", ha="right", color="white", weight="bold")
    ax.set(yticks=[0, 1], yticklabels=["Exported", "Matched"], xlim=(0, 1.05), ylim=(-.65, 1.55),
           xlabel="Graphene first-ring amplitude relative to reference",
           title="B   abTEM at 300 kV · 10 ppm")
    ax.text(.99, 0, f"−{100*(1-values[1]):.1f}%", ha="right", va="center", color="#a4391b",
            fontsize=15, weight="bold")


# The kit announces its automatic first-run patch on stdout.
with redirect_stdout(sys.stderr):
    tem = tk.connect()
tem.use_preset("generic200")
tem.set(mode="tem")
rows = []
for kv in [80, 200, 300]:
    tem.set(specimen="bio", kV=kv, corrector=True, fov_nm=10, defocus_nm=-10, realistic=False)
    lam = wavelength_A(kv)
    f = (1 + kv / 510.99895) / (1 + kv / 1021.9979)
    for ppm in [0, 5, 7.5, 10]:
        x = ppm * 1e-6
        voltage = math.sqrt((2e-5)**2 - (2*x/f)**2)
        tem.set(specimen="bio", kV=kv, corrector=True, fov_nm=10, defocus_nm=-10, realistic=False)
        tem.set_profile(dict(tem.profile(), Cc=.5, dE=.05, dII=x, dVV=voltage))
        a = tem.acquire()
        if not ppm:
            ref = a
            if kv != 200:
                continue
            tem.set(specimen="bio", kV=kv, corrector=True, fov_nm=10, defocus_nm=-10, realistic=False)
            a = tem.acquire()
        px = a.meta["calibration"]["pixel_A"]
        spread = 5e6*f*math.hypot(2e-5, .05/2.35482/(1000*kv))
        limit = min(.85, (6/(np.pi*lam*spread)**2)**.25)
        assert limit < .8/(2*px) and .12*px*len(a.arrays["image"]) > 3
        fit = envelope_log_ratio(a.arrays["image"], ref.arrays["image"], px, .12, limit,
                                 basis_fn=lambda k: (np.pi*lam)**2*k**4)
        alt = (5e6*2*x)**2*(f*f-1)
        rows.append(dict(kV=kv, ppm=ppm, dVV=voltage, kmax_invA=limit, excess_A2=fit["c1"],
                         fit_se_A2=fit["c1_err"], alternative_A2=alt,
                         reported_rms_A=a.meta["optics"]["focal_spread_A"], matched_rms_A=spread))
        if "--check-fix" in sys.argv:
            assert abs(fit["c1"]) <= 75 and abs(rows[-1]["reported_rms_A"]-spread) < .01, rows[-1]
        else:
            assert abs(fit["c1"]-alt) < max(.05*alt, 1), rows[-1]
save(rows)
