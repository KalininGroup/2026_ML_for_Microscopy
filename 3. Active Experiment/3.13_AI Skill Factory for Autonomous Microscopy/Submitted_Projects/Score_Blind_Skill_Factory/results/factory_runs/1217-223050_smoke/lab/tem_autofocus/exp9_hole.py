import sys, time, importlib.util, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition
spec = importlib.util.spec_from_file_location("sk_try1", "results/factory_runs/1217-223050_smoke/round1/tem_autofocus/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
positions = [(-2.4, -0.9), (1.3, 2.8), (-2.4, 2.1), (-2.75, 4.0), (4.0, 1.5), (-2.4, -0.9)]
with twin(slot=11) as port:
    m = sk.connect(port)
    for i, (x, y) in enumerate(positions):
        params, truth = sk.prepare(m, "tem_autofocus", 20 + i)
        m.specimen.stage.absolute_move(StagePosition(x=x * 1e-6, y=y * 1e-6, a=0.0, b=0.0))
        p0 = m.specimen.stage.position
        before = sk.metrics(m)["defocus_nm"]
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        p1 = m.specimen.stage.position
        ok, det = sk.check(m, "tem_autofocus", params, truth, out)
        print("hole-start (%.2f,%.2f)um before %8.1f after %8.2f ok=%s %.2fs stage moved back err (nm) %.1f,%.1f  %s" % (
            x, y, before, det["defocus_nm"], ok, dt, (p1.x - p0.x) * 1e9, (p1.y - p0.y) * 1e9, out), flush=True)
