"""Fit TEM-view's five 200 kV Au images. Transfer adapted from 1.9 and js/sim.js."""

import json
import subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from stem import DATA, META

FOCUS = np.array(META["files"]["tem_focal_series.npz"]["defocus_nm_nominal"])
LIMITS = META["fit_these"]
E = 200000.0
FACTOR = 1e7 * (1 + E / 510998.95) / (1 + E / (2 * 510998.95))


def spread(cc, de, profile):
    return (
        FACTOR
        * cc
        * np.sqrt(
            (de / (2.355 * E)) ** 2 + profile["dVV"] ** 2 + 4 * profile["dII"] ** 2
        )
    )


def compatible(width, profile):
    c0, c1 = LIMITS["Cc"]["allowed"]
    e0, e1 = LIMITS["dE"]["allowed"]
    lower = max(c0, width / spread(1, e1, profile))
    upper = min(c1, width / spread(1, e0, profile))
    if lower > upper + 1e-10:
        raise ValueError("Focal spread outside allowed ranges")

    def pair(cc):
        de = (
            2.355
            * E
            * np.sqrt(
                max(
                    0,
                    (width / (FACTOR * cc)) ** 2
                    - profile["dVV"] ** 2
                    - 4 * profile["dII"] ** 2,
                )
            )
        )
        return dict(Cc=float(np.clip(cc, c0, c1)), dE=float(np.clip(de, e0, e1)))

    return [pair(lower), pair((lower + upper) / 2), pair(upper)]


class Optics:
    def __init__(self, mag):
        model = json.loads(
            subprocess.check_output(
                ["node", str(Path(__file__).with_name("exit_wave.mjs")), str(mag)]
            )
        )
        self.lam = model["lam"]
        f = np.fft.fftfreq(256, model["dx"])
        self.q = f[:, None] ** 2 + f**2
        wave = np.array(model["re"]) + 1j * np.array(model["im"])
        self.spectrum = np.fft.fft2(wave.reshape(256, 256))
        if model["aperture"] is not None:
            self.spectrum[np.sqrt(self.q) * self.lam > model["aperture"] * 0.001] = 0

    def render(self, p, focus=FOCUS):
        cs, width, conv = p
        df = 10 * focus[:, None, None]
        q, lam = self.q, self.lam
        radial = cs * 1e7 * lam**2 * q
        h = np.exp(
            -0.5 * (np.pi * lam * width * q) ** 2
            - (np.pi * conv * 0.001) ** 2 * q * (df + radial) ** 2
            - 1j * np.pi * lam * q * (df + 0.5 * radial)
        )
        images = abs(np.fft.ifft2(h * self.spectrum)[:, 16:-16, 16:-16]) ** 2
        return images / images.mean(axis=(1, 2), keepdims=True)

    def fit(self, images, profile):
        if (
            images.shape != (5, 224, 224)
            or not np.isfinite(images).all()
            or images.min() < 0
            or np.any(images.std(axis=(1, 2)) == 0)
        ):
            raise ValueError("Invalid focal series")
        obs = images.astype(float)
        means = obs.mean(axis=(1, 2), keepdims=True)
        root = np.sqrt(obs / means)
        lo, hi = np.array(
            [LIMITS[k]["allowed"] for k in ("CsUnc", "Cc", "dE", "convTEM")]
        ).T
        bounds = [[v[0], spread(v[1], v[2], profile), v[3]] for v in (lo, hi)]

        def loss(p):
            return (np.sqrt(self.render(p)) - root).ravel()

        def coarse(cs):
            return np.linalg.norm(
                np.sqrt(self.render([cs, 40, 0.08], FOCUS[::4])) - root[::4]
            )

        start = min(np.linspace(lo[0], hi[0], 81), key=coarse)
        opt = least_squares(
            loss, [start, 40, 0.08], bounds=bounds, x_scale="jac", ftol=1e-8
        )
        if not opt.success:
            raise RuntimeError(opt.message)
        cs, width, conv = opt.x
        pred = self.render(opt.x) * means
        diagnostics = np.mean((obs - pred) ** 2 / pred, axis=(1, 2))
        return dict(
            CsUnc=cs,
            spread_A=width,
            convTEM=conv,
            curve=compatible(width, profile),
            pearson_per_pixel=diagnostics.tolist(),
        )


def acquire(tem, profile):
    tem.set_profile(profile)
    frames = []
    for z in FOCUS:
        tem.set(
            mode="tem",
            specimen="au",
            kV=200,
            corrector=False,
            fov_nm=20,
            defocus_nm=int(z),
            dose=400,
        )
        frames.append(tem.acquire().image)
    return np.array(frames, dtype=float)


def measured():
    with np.load(DATA / "tem_focal_series.npz") as data:
        if not np.array_equal(data["defocus_nm_nominal"], FOCUS):
            raise ValueError("Unexpected focus order")
        return data["images"]
