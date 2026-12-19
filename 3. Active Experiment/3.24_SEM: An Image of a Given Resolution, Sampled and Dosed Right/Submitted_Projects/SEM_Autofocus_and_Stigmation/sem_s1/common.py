"""Shared helpers for the S1 solvers: only SmartSEM calls and public calibration constants."""
import os
import tempfile

import numpy as np


S1 = {
    "S1-a": dict(eht_kv=15.0, target_nm=2.0, store_name="1024 * 768", width=1024, height=768),
    "S1-b": dict(eht_kv=5.0, target_nm=4.0, store_name="1024 * 768", width=1024, height=768),
    "S1-c": dict(eht_kv=15.0, target_nm=10.0, store_name="2048 * 1536", width=2048, height=1536),
}
REF_WIDTH_M = 1003.4e-3          # field width = 1003.4 mm / mag (README, SEMCAL)
E = 1.602176634e-19


def grab_img(twin):
    """Grab the current frame through SmartSEM (which writes a TIFF) and return it as an array."""
    from PIL import Image
    fd, path = tempfile.mkstemp(prefix="s1_grab_", suffix=".tif")
    os.close(fd)
    try:
        code = twin.Grab(0, 0, 1024, 768, 0, path)
        if code != 0:
            raise RuntimeError("Grab failed %s" % code)
        with Image.open(path) as im:
            return np.array(im)
    finally:
        os.remove(path)


def get(twin, name):
    return twin.Get(name, 0)[1]
