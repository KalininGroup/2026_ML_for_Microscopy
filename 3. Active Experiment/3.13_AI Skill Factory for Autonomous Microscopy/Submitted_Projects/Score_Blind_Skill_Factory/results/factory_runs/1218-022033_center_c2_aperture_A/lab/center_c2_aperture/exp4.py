import importlib.util
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import Point
sk = bench()
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try1/skill.py")
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
Is = [0.425, 0.435, 0.445, 0.455, 0.47, 0.48, 0.49, 0.50, 0.51, 0.52]
with twin(slot=11) as port:
    m = sk.connect(port)
    sk.prepare(m, "center_c2_aperture", 3)
    s.run(m)
    ap = m.optics.aperture_mechanisms.C2
    p = ap.position
    for dx in (0, 1e-6):
        ap.position = Point(p.x + dx, p.y)
        print("dx", dx, "metric", sk.metrics(m)["c2Aperture"])
        for I in Is:
            m.optics.intensity = I
            r = s._beam(m, 512, 0.1)
            print(I, np.round(r[0], 2), round(r[1], 3), r[2])
