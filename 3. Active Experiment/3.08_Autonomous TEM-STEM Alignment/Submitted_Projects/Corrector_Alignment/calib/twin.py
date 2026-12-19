"""Renders the three mystery-A acquisitions on the twin for a given profile (challenge 3.7 / 01 Track A)."""
import sys
sys.path.insert(0, "vendor/TEM-view-hackathon-2026/kit")
import numpy as np, temview_kit as tk

D = "vendor/TEM-view-hackathon-2026/challenges/01-twin-vs-reality/data/mystery-A"
FIT = ("CsUnc", "Cc", "dE", "convTEM", "magCal", "camLCal", "ellip", "ellipAng", "sourceSize", "scanAspect", "scanShear")
DFS = (-150, -120, -90, -60, -30)


def load():
    s = np.load(f"{D}/tem_focal_series.npz")["images"].astype(float)
    d = np.load(f"{D}/diffraction_au.npz")["pattern"].astype(float)
    h = np.load(f"{D}/stem_haadf_sto.npz")["image"].astype(float)
    return s, d, h


def render(m, prof, which=("tem", "diff", "stem"), rng=None):
    """Noise-free renders unless rng is given (then Poisson at 200 counts/px mean)."""
    m.set_profile(prof)
    out = {}
    if "tem" in which:
        m.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400)
        out["tem"] = np.array([np.asarray(_acq(m, defocus_nm=df).image, float) for df in DFS])
    if "diff" in which:
        m.set(mode="diff", specimen="au", kV=200, camera_length_mm=1000)
        out["diff"] = np.asarray(m.acquire().image, float)
    if "stem" in which:
        m.set(mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5, convergence_mrad=22, detector="haadf")
        out["stem"] = np.asarray(m.acquire().image, float)
    if rng is not None:
        for k, v in out.items():
            out[k] = rng.poisson(np.clip(v, 0, None) / v.mean() * 200).astype(float)
    return out


def _acq(m, **kw):
    m.set(**kw)
    return m.acquire()
