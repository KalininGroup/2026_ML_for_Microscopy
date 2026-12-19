import sys
from factory.twin import twin, bench
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    C2 = m.optics.aperture_mechanisms.C2
    for seed in (7, 31, 92, 200):
        params, truth = sk.prepare(m, "center_c2_aperture", seed)
        p = C2.position
        print("seed", seed, "start pos=(%.2f,%.2f)um metric=%.4f" % (p.x * 1e6, p.y * 1e6, sk.metrics(m)["c2Aperture"]), "aperture", C2.aperture.diameter)
        C2.reset_positions()
        p = C2.position
        print("   after reset pos=(%.2f,%.2f)um metric=%.4f" % (p.x * 1e6, p.y * 1e6, sk.metrics(m)["c2Aperture"]))
