"""The TEM-view twin through the organisers' kit: simulate the three mystery acquisitions for a given profile."""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
os.environ.setdefault("TEMVIEW_ROOT", str(EXT / "TEM-view"))
sys.path.insert(0, str(EXT / "TEM-view-hackathon-2026" / "kit"))
import temview_kit as tk  # noqa: E402

DATA = EXT / "TEM-view-hackathon-2026" / "challenges" / "01-twin-vs-reality" / "data" / "mystery-A"
FIT = ["CsUnc", "Cc", "dE", "convTEM", "magCal", "camLCal", "ellip", "ellipAng", "sourceSize", "scanAspect", "scanShear"]
DEFOCI = [-150.0, -120.0, -90.0, -60.0, -30.0]
COUNTS = 200.0

_tem = None
_mag = {}  # the magCal each image mode's potential was built for, in the current TEM-view process


def tem():
    global _tem
    if _tem is None:
        _tem = tk.connect()
    return _tem


def fresh():
    """Start a new TEM-view process, so that its cache of projected potentials is empty."""
    global _tem
    if _tem is not None:
        try:
            _tem.close()
        except Exception:
            pass
    _tem = tk.connect()
    _mag.clear()


GUARD = [True]


class cached:
    """Within this block, magnification changes reuse TEM-view's cache (fast, but each image is only good to one cache
    tread, about 1e-4 in magCal). Used for coarse searches; the block ends with a fresh process."""

    def __enter__(self):
        GUARD[0] = False

    def __exit__(self, *exc):
        GUARD[0] = True
        fresh()


def _same_magnification(mode, profile):
    """TEM-view caches each projected potential under a key that rounds the pixel size to 1e-4 Å (sim.js, maps()). In a
    long-lived process an image at a new magnification can therefore reuse the potential built for an earlier, slightly
    different one, so the output depends on the call history and moves in steps: treads 1.1e-4 wide in magCal for the
    TEM images and 4.5e-4 for STEM. A local optimiser stops on whatever tread edge it meets. Whenever the magnification
    changes we start a new process, so every image is computed for the magnification asked for, as a fresh TEM-view
    would compute it."""
    if not GUARD[0]:
        return
    m = float(profile.get("magCal", 1.0))
    if mode in _mag and _mag[mode] != m:
        fresh()
    _mag[mode] = m


def base_profile():
    return dict(tem().profile())


def load_mystery(folder=DATA):
    z = np.load(folder / "tem_focal_series.npz")
    return dict(series=z["images"].astype(float), defoci=list(map(float, z["defocus_nm_nominal"])),
                diffraction=np.load(folder / "diffraction_au.npz")["pattern"].astype(float),
                stem=np.load(folder / "stem_haadf_sto.npz")["image"].astype(float))


def _img(acq):
    arr = acq.arrays
    return np.array(arr["pattern"] if "pattern" in arr else arr["image"], dtype=float)


def sim_tem(profile, defoci=DEFOCI, stage=(0.0, 0.0)):
    _same_magnification("tem", profile)
    t = tem()
    t.set_profile({**profile, "corrector": False})
    t.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400)
    if stage != (0.0, 0.0):
        t.move(*stage)
    out = []
    for df in defoci:
        t.set(defocus_nm=float(df))
        out.append(_img(t.acquire()))
    if stage != (0.0, 0.0):
        t.move(-stage[0], -stage[1])
    return np.array(out)


def sim_diffraction(profile, stage=(0.0, 0.0)):
    t = tem()
    t.set_profile(profile)
    t.set(mode="diff", specimen="au", kV=200, camera_length_mm=1000)
    if stage != (0.0, 0.0):
        t.move(*stage)
    a = _img(t.acquire())
    if stage != (0.0, 0.0):
        t.move(-stage[0], -stage[1])
    return a


def sim_stem(profile, stage=(0.0, 0.0)):
    _same_magnification("stem", profile)
    t = tem()
    t.set_profile({**profile, "corrector": True})
    t.set(mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5, detector="haadf", convergence_mrad=22, defocus_nm=0)
    if stage != (0.0, 0.0):
        t.move(*stage)
    a = _img(t.acquire())
    if stage != (0.0, 0.0):
        t.move(-stage[0], -stage[1])
    return a


def noisy(img, rng, counts=COUNTS):
    """Poisson noise at a mean of `counts` per pixel, the way the mystery data was recorded."""
    lam = np.clip(img, 0, None) / max(img.mean(), 1e-12) * counts
    return rng.poisson(lam).astype(float)
