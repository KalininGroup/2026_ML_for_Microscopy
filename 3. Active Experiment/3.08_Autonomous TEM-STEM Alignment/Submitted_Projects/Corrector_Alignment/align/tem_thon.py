"""TEM focus and stigmation from our own Thon-ring fit (thon.py), no analyze() call.

Cs comes from the published Scherzer target (Δf_S = -1.2 sqrt(Cs λ)), λ from state(). Images are taken at the
end of the knob furthest from focus, and the fit treats the read-back knob values as exact offsets.
"""
import math

import numpy as np

from thon import Series

# The defocus knob stops at ±150 nm (a set beyond it is clamped). With df0 the true defocus at knob 0,
# the series goes to whichever end of the knob puts |df0 + knob| furthest from focus: always 150 nm or
# more, where a 224 px frame still shows 6+ rings. Underfocus alone reached only -90 nm when df0 was
# +60 nm (seed 107, 6 rings fewer) and the fit lost the basin: 0 against 94 for the baseline.
KNOBS = (150.0, 130.0, 110.0, 90.0)


def _vec(mag, deg):
    return mag * math.cos(math.radians(2 * deg)), mag * math.sin(math.radians(2 * deg))


def _series(tem, lam, cs, knobs):
    s = Series(lam, cs)
    for kn in knobs:
        tem.set(defocus_nm=kn)
        a = tem.acquire()
        s.add(np.asarray(a.image, float), a.calibration["pixel_A"], tem.state()["defocus_nm"] * 10.0)
    return s


def tem_thon(tem, task):
    """Aligns, and gives back the final fit cost (negative mean ring correlation; about -0.4 when good)."""
    dfT = task["target"]["df_true_nm"]
    lam = tem.state()["wavelength_pm"] / 100.0
    cs = (dfT * 10 / 1.2) ** 2 / lam
    # Published range: true defocus at knob 0 lies within dfT ± 140 nm.
    lo, hi = (dfT - 160) * 10, (dfT + 160) * 10

    # Round 1: one frame at each end of the knob, wide search for df0 (true defocus at knob 0) and A1.
    s = _series(tem, lam, cs, (-150.0, 150.0))
    df0, ax, ay, w, _ = s.fit(lo, hi, astig_max=700.0)
    # Correct astigmatism, then a full series around deep underfocus with round A1.
    kx, ky = _vec(tem.state()["aberrations"]["A1"], tem.state()["aberrations"]["A1a"])
    for _ in range(2):
        nx, ny = kx - ax / 10, ky - ay / 10
        tem.aberrations(A1=(math.hypot(nx, ny), math.degrees(math.atan2(ny, nx)) / 2 % 180))
        kx, ky = nx, ny
        end = 1.0 if df0 > 0 else -1.0
        s = _series(tem, lam, cs, [end * k for k in KNOBS])
        df0, ax, ay, w, c = s.fit(x0=np.array([df0, 0.0, 0.0, w]))
    nx, ny = kx - ax / 10, ky - ay / 10
    tem.aberrations(A1=(math.hypot(nx, ny), math.degrees(math.atan2(ny, nx)) / 2 % 180))
    tem.set(defocus_nm=dfT - df0 / 10)
    return c
