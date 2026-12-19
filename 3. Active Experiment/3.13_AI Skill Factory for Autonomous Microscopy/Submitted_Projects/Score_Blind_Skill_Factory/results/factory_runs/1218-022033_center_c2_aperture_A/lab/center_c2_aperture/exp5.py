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
    ap = m.optics.aperture_mechanisms.C2
    p = ap.position
    print("end metric", sk.metrics(m)["c2Aperture"], r["jacobian_px_per_um"], r["intensities"])
    g = np.arange(-0.8, 0.81, 0.2)
    M = np.zeros((len(g), len(g)))
    for i, dy in enumerate(g):
        for j, dx in enumerate(g):
            ap.position = Point(p.x + dx * 1e-6, p.y + dy * 1e-6)
            M[i, j] = sk.metrics(m)["c2Aperture"]
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    print(M)
    i, j = np.unravel_index(M.argmin(), M.shape)
    print("min at dx,dy um", g[j], g[i], M.min())
    I1, I2 = r["intensities"]
    for dx, dy in ((0, 0), (g[j], g[i])):
        ap.position = Point(p.x + dx * 1e-6, p.y + dy * 1e-6)
        print(dx, dy, s._shift(m, I1, I2, 512, 0.2)[0])
