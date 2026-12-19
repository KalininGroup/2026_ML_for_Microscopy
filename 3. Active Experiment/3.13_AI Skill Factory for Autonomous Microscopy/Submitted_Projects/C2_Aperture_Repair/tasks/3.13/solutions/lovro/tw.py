"""Development helpers (factory side; may use twin truth). Not used by the skills."""
import sys, os, json, math, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ext" / "MLM3_Challenges"))
from mlm3 import skills as bench
import numpy as np
from autoscript_tem_microscope_client.structures import StagePosition, Point
from autoscript_tem_microscope_client.enumerations import CameraType
def connect():
    return bench.connect(int(os.environ.get("TWIN_PORT", 7524)))   # TWIN_PORT=7534: the calibration-off dev twin
def metrics(m):
    return bench.metrics(m)

def flu(m, exp=0.02, n=512):
    scr = m.detectors.screen
    if str(scr.position) != "Inserted":
        scr.insert()
    return m.acquisition.acquire_camera_image(CameraType.FLUCAM, n, exp)

def beam_stats(a):
    a = a.astype(float)
    peak = np.percentile(a, 99.95); med = np.median(a)
    if peak < max(5 * med, 20):
        return None
    ys, xs = np.nonzero(a > 0.25 * peak)
    n = a.shape[0]
    u = (xs + 0.5) / (n / 2) - 1; v = 1 - (ys + 0.5) / (n / 2)
    return dict(c=(round(u.mean(), 3), round(v.mean(), 3)), r=round(2 * math.sqrt(max((u.var() + v.var()) / 2, 0)), 3), n=len(xs), peak=float(peak))
