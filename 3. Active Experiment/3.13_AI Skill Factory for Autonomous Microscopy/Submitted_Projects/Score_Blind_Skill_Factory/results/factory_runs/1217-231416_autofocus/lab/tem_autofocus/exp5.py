"""Dense scan of +-tilt image pairs vs TRUE defocus for failing seeds; raw images saved for offline analysis."""
import sys, time
import numpy as np
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

LAB = "<repo>/results/factory_runs/1217-231416_autofocus/lab/tem_autofocus/"
TILT = 0.008
sk = bench()
cases = [("s3", 3, None), ("s6", 6, None), ("s10", 10, None), ("s4", 4, None), ("hole", 3, (3.0e-6, 0.0))]
TRUE = np.arange(-3500, 3501, 500.0)

with twin(slot=11) as port:
    m = sk.connect(port)
    f = m.optics.focusing.tem
    d = m.optics.deflectors
    for name, seed, pos in cases:
        sk.prepare(m, "tem_autofocus", seed)
        if pos:
            m.specimen.stage.absolute_move(StagePosition(x=pos[0], y=pos[1], a=0.0, b=0.0))
        f.defocus = 0.0
        d00 = sk.metrics(m)["defocus_nm"]
        P, M, U, tr = [], [], [], []
        sign = 1
        for D in TRUE:
            f.defocus = float((D - d00) * 1e-9)
            tr.append(sk.metrics(m)["defocus_nm"])
            imgs = {}
            for s in (sign, -sign):
                d.beam_tilt = (s * TILT, 0.0)
                imgs[s] = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1).data.astype(np.float32)
            sign = -sign
            P.append(imgs[1]); M.append(imgs[-1])
        d.beam_tilt = (0.0, 0.0)
        np.savez_compressed(LAB + "scan_%s.npz" % name, plus=np.array(P), minus=np.array(M), true=np.array(tr), z=(TRUE - d00) * 1e-9)
        print(name, "saved", np.round(tr, 0), flush=True)
