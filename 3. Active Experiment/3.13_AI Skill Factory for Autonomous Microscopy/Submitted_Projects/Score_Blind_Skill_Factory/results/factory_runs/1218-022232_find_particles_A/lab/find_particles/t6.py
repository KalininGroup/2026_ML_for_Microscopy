import sys, math, importlib.util, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import Point, StagePosition
sk = bench()
P = "results/factory_runs/1218-022232_find_particles_A/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk1", P); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
def ang(v): return math.degrees(math.atan2(v[1], v[0]))
with twin(slot=23) as port:
    m = sk.connect(port)
    for s in [int(a) for a in sys.argv[1:]]:
        params, truth = sk.prepare(m, "find_particles", s)
        m.optics.intensity = m.optics.intensity * 0.6
        R, px = S._snap(m, 1024, 0.5)
        E0 = S._evidence(R)
        p0 = m.specimen.stage.position
        print("seed", s, "px", px)
        for name, amt in (("stage500", 500e-9), ("stage900", 900e-9)):
            for j, u in enumerate(((1, 0), (0, 1))):
                m.specimen.stage.absolute_move(StagePosition(x=p0.x + u[0] * amt, y=p0.y + u[1] * amt))
                img, _ = S._snap(m, 1024, 0.5)
                dx, dy, z = S._peak(S._corr(E0, S._evidence(img)), excl=8)
                print(name, u, "shift px", round(dx, 1), round(dy, 1), "z", round(z), "ang", round(ang((dx, dy)), 2), "px/nm", round(math.hypot(dx, dy) / (amt * 1e9), 3))
            m.specimen.stage.absolute_move(StagePosition(x=p0.x, y=p0.y))
        for amt in (0.3e-6, 0.6e-6):
            for j, u in enumerate(((1, 0), (0, 1))):
                m.optics.deflectors.image_shift = Point(u[0] * amt, u[1] * amt)
                img, _ = S._snap(m, 1024, 0.5)
                dx, dy, z = S._peak(S._corr(E0, S._evidence(img)), excl=8)
                print("imgshift", amt, u, "shift px", round(dx, 1), round(dy, 1), "z", round(z), "ang", round(ang((dx, dy)), 2), "px/nm", round(math.hypot(dx, dy) / (amt * 1e9), 3))
            m.optics.deflectors.image_shift = Point(0, 0)
