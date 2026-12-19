# Adapted from MLM3_Challenges for standalone use.
from __future__ import annotations

import math

import numpy as np

from .microscope import GeminiSEM


def fields(n, specimen="tin_balls", seed=0, eht_kv=15.0, mags=(2000.0, 50000.0), store=1, aperture=None,
           defocus_um=(-30.0, 30.0), spread_mm=5.0, detector="InLens", sem=None):
    if seed >= 1000:
        raise PermissionError("training data with truth: practice seeds (< 1000) only")
    sem = sem or GeminiSEM(task="S2", seed=seed, specimen=specimen, drift=True)
    rng = np.random.default_rng(10_000 + seed)
    sem.set_eht(eht_kv)
    if aperture is not None:
        sem.set_aperture(aperture)
    sem.set_detector(detector)
    x0, y0 = sem._specimen_origin
    for i in range(int(n)):
        r = spread_mm * math.sqrt(rng.uniform()); a = rng.uniform(0, 2 * math.pi)
        sem.move_stage(x_mm=x0 + r * math.cos(a), y_mm=y0 + r * math.sin(a))
        mag = float(math.exp(rng.uniform(math.log(mags[0]), math.log(mags[1]))))
        sem.set_scan(store=store, mag=mag, scan_rate=int(rng.integers(4, 8)))


        fw_um = 1003.4e3 / mag
        xc = (sem.stage["x_mm"] - x0) * 1e3; yc = (sem.stage["y_mm"] - y0) * 1e3
        h0 = float(np.median(sem.specimen.render(xc, yc, fw_um / 48, 48, 36)["h"]))
        sem.set_wd(sem.stage_wd_mm() - h0 * 1e-3 + rng.uniform(*defocus_um) * 1e-3)
        shot = sem.acquire()
        L = sem.truth()["last"]
        yield dict(image=shot["image"], display=shot["display"], height_um=L["height_um"], defocus_m=L["defocus_m"], material=L["material"],
                   meta=dict(index=i, specimen=specimen, seed=seed, mag=mag, eht_kv=eht_kv,
                             pixel_size_nm=shot["pixel_size_nm"], wd_mm=shot["wd_mm"], stage=dict(sem.stage),
                             probe_current_A=shot["probe_current_A"], clock_s=sem.clock_s))
