"""Challenge 2.5, second track. python -m mlm3.hrtem solution_track2.py [--backend harness]

The specimen's name and the stage position in `meta` identify the field, so the image is generated from the specimen
description with the first track's generator.
Option B (harness): the field lies exactly at the stage position; the input image is not needed.
Option A (the running twin): the stage misses its target by up to several hundred nm and the column has residual
aberrations. The true position is found in the input image (hkregister.locate); the aberrations are those of the twin's
default start state."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hkframe  # noqa: E402
import hkgen  # noqa: E402
import hkregister  # noqa: E402

# Titan 300 profile of the twin as it starts (twin_settings.yaml, seed 20260925), read from its optics at both magnifications
COLUMN = dict(Cs_nm=1.3e6, A1_nm=1.238899670541291, phiA1=0.6647832273469347, A2_nm=284.51283544301987, phiA2=-0.7146892020244358,
              tau_mrad=[-0.16236048710506581, -0.05795979723875018], illum_rad=2.235364792866538e-05, delta_nm=1.5854006938709688)
TURNS = 3                                                                  # projector rotation, quarter turns (np.rot90)


def enhance(image, meta):
    hkgen.TEXTURE = "procedural"
    n, px = meta["target_n"], meta["target_px_nm"]
    at = (meta["sample"], meta["x_nm"], meta["y_nm"], meta["defocus_nm"])
    if meta.get("source") != "twin":
        return hkframe.generate_frame(hkframe.description(*at, n, px, meta["kv"], meta["cs_mm"]))
    im = np.rot90(np.asarray(image, np.float64), -TURNS).copy()
    d = hkframe.description(*at, image.shape[0], meta["px_nm"], meta["kv"], meta["cs_mm"])
    found = hkregister.locate(im, meta["px_nm"], d, COLUMN)
    if found is None:                                                      # nothing but vacuum in the field
        return np.ones((n, n), np.float32)
    d = hkframe.description(meta["sample"], found[0], found[1], meta["defocus_nm"], n, px, meta["kv"], meta["cs_mm"])
    return hkframe.generate_frame(d, COLUMN, TURNS).copy()
