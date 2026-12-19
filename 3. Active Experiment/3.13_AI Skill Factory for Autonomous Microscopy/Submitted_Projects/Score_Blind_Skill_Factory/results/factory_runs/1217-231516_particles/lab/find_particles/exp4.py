"""座標のずれ: ステージ読み値 vs 像中心の正解（mtruth）を、数 seed で測る。画像は撮らない（速い）。"""
import json, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType

sk = bench()
seeds = [int(a) for a in sys.argv[1:]] or [7, 11, 23, 5, 5]
with twin(slot=17) as port:
    m = sk.connect(port)
    cfg = sk._cfg(m)
    for i, seed in enumerate(seeds):
        p_before = m.specimen.stage.position
        params, truth = sk.prepare(m, "find_particles", seed)
        p = m.specimen.stage.position
        m.acquisition.acquire_camera_image(CameraType.BM_CETA, 64, 0.05)
        L = json.loads(cfg.get_value("twin.mtruth"))
        if i == 0:
            print("mtruth keys", list(L.keys()), json.dumps(L)[:600])
        last = L["last"]
        C = last["centre_nm"]
        print("seed", seed, "before(nm)", round(p_before.x * 1e9, 1), round(p_before.y * 1e9, 1),
              "reading", round(p.x * 1e9, 1), round(p.y * 1e9, 1),
              "mtruth centre", round(C[0], 1), round(C[1], 1),
              "=> centre-reading", round(C[0] - p.x * 1e9, 1), round(C[1] - p.y * 1e9, 1),
              "field", round(last.get("field_nm", 0), 1), "mag", m.optics.magnification.value.nominal)
        # 同じ場所へ、もう一度（ステージの再現性）
        m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y, a=0.0, b=0.0))
        time.sleep(0.5)
        m.acquisition.acquire_camera_image(CameraType.BM_CETA, 64, 0.05)
        L2 = json.loads(cfg.get_value("twin.mtruth"))["last"]
        print("   re-move to same reading -> centre", [round(v, 1) for v in L2["centre_nm"]], "(was", [round(v, 1) for v in C], ")")
        print("   keys of last:", list(last.keys()))
