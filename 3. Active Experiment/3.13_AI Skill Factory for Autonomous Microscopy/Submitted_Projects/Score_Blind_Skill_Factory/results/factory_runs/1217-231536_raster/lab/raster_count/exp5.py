import json, math, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [7]
with twin(slot=19) as port:
    m = sk.connect(port)
    cfg = m.service.autoscript.server.configuration
    last = lambda: json.loads(cfg.get_value("twin.mtruth"))["last"]
    st = m.specimen.stage
    for seed in seeds:
        params, truth = sk.prepare(m, "raster_count", seed)
        m.optics.intensity = 0.40
        print("seed", seed, "region", np.round(params["region_nm"], 0))
        pts = [(0, 0), (1000, 0), (0, 1000), (1000, 1000), (-1000, -1000), (1000, 0), (0, 0), (2000, 0), (0, 2000), (1103, -1099)]
        out = []
        for (x, y) in pts:
            st.absolute_move(StagePosition(x=x * 1e-9, y=y * 1e-9))
            p = st.position
            m.acquisition.acquire_camera_image(CameraType.BM_CETA, 128, 0.05)
            c = np.array(last()["centre_nm"])
            out.append((x, y, p.x * 1e9, p.y * 1e9, c[0], c[1]))
            print("cmd (%6d,%6d) rep (%8.1f,%8.1f) true (%8.1f,%8.1f) err (%7.1f,%7.1f)" % (x, y, p.x * 1e9, p.y * 1e9, c[0], c[1], c[0] - x, c[1] - y))
        # linear fit true = A cmd + b
        X = np.array([[o[0], o[1], 1] for o in out], float)
        Y = np.array([[o[4], o[5]] for o in out], float)
        coef, res, *_ = np.linalg.lstsq(X, Y, rcond=None)
        print("fit true = A cmd + b: A=", np.round(coef[:2].T, 4).tolist(), "b=", np.round(coef[2], 1).tolist(), "resid rms", np.sqrt(np.mean((X @ coef - Y) ** 2)))
