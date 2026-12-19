"""Factory-side helpers: connect to the twin, prepare a bench task, read ground truth (factory only, never in skills)."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "MLM3_Challenges"))
import numpy as np  # noqa: E402
from mlm3 import skills as bench  # noqa: E402
from autoscript_tem_microscope_client.enumerations import CameraType  # noqa: E402


def connect():
    return bench.connect()


def truth(m):
    return bench.metrics(m)


def mtruth(m):
    return json.loads(bench._cfg(m).get_value("twin.mtruth"))


def grab(m, n=512, t=0.2):
    t0 = time.time()
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x, time.time() - t0
