import importlib.util
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import Point
sk = bench()
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try1/skill.py")
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
with twin(slot=11) as port:
    m = sk.connect(port)
    sk.prepare(m, "center_c2_aperture", 3)
    r = s.run(m)
    print(r)
    print("metric", sk.metrics(m)["c2Aperture"])
    ap = m.optics.aperture_mechanisms.C2
    p = ap.position
    for I1, I2 in ((0.43, 0.52), (0.42, 0.50), (0.44, 0.50), (0.43, 0.54)):
        d, ok = s._shift(m, I1, I2, 512, 0.2)
        print(I1, I2, d, ok)
    # metric vs position scan along x, y
    for dx, dy in ((1e-6, 0), (-1e-6, 0), (0, 1e-6), (0, -1e-6)):
        ap.position = Point(p.x + dx, p.y + dy)
        print(dx, dy, sk.metrics(m)["c2Aperture"], s._shift(m, 0.43, 0.52, 512, 0.2)[0])
