"""stage 読み値 -> 像中心の正解。経路依存か（同じ点を別の経路から再訪）、原点 (0,0) はどこか、局所の倍率は。"""
import json, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType

sk = bench()
with twin(slot=17) as port:
    m = sk.connect(port)
    cfg = sk._cfg(m)
    params, truth = sk.prepare(m, "find_particles", 7)
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: v.nominal)  # 7300x like the skill

    def go(x, y, label):
        m.specimen.stage.absolute_move(StagePosition(x=x * 1e-9, y=y * 1e-9, a=0.0, b=0.0))
        p = m.specimen.stage.position
        m.acquisition.acquire_camera_image(CameraType.BM_CETA, 64, 0.05)
        C = json.loads(cfg.get_value("twin.mtruth"))["last"]["centre_nm"]
        print("%-8s cmd (%7.1f,%7.1f) read (%7.1f,%7.1f) true (%7.1f,%7.1f)  true-read (%7.1f,%7.1f)" % (
            label, x, y, p.x * 1e9, p.y * 1e9, C[0], C[1], C[0] - p.x * 1e9, C[1] - p.y * 1e9), flush=True)
        return np.array(C)

    A = (500.0, 1500.0); B = (-1500.0, 0.0); Z = (0.0, 0.0); D = (2000.0, -2000.0)
    seq = [("A1", A), ("B1", B), ("A2", A), ("Z1", Z), ("A3", A), ("D1", D), ("A4", A), ("B2", B), ("Z2", Z),
           ("A+x500", (A[0] + 500, A[1])), ("A+x1000", (A[0] + 1000, A[1])), ("A+y500", (A[0], A[1] + 500)),
           ("A5", A), ("Z3", Z), ("Z4", Z)]
    res = {}
    for lab, (x, y) in seq:
        res[lab] = go(x, y, lab)
