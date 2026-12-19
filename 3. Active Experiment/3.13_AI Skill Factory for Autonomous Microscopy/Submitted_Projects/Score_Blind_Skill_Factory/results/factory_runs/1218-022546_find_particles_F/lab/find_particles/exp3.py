import sys, importlib.util, math
import numpy as np
sys.path.insert(0, '<repo>')
from factory.twin import twin, bench
sk = bench()
skills = sk
spec = importlib.util.spec_from_file_location("s", '<repo>/results/factory_runs/1218-022546_find_particles_F/loop2/find_particles/try2/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[1])
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    m.optics.intensity = 0.577
    print("start true df", sk.metrics(m)["defocus_nm"])
    for r in (-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2):
        m.optics.focusing.tem.defocus = r * 1e-6
        d, _ = mod._grab(m, 512, 0.5)
        print(r, "true", round(sk.metrics(m)["defocus_nm"]), "tex", round(mod._texture(d) * 1e3, 3))
    m.optics.focusing.tem.defocus = -sk.metrics(m)["defocus_nm"] * 1e-6 + m.optics.focusing.tem.defocus
    print("true df now", sk.metrics(m)["defocus_nm"])
    res = mod.run(m, debug=True, **params)
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
    ps = [p for p in skills._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
          if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
          and params["aspect"][0] <= skills._aspect(p) <= params["aspect"][1]]
    det = np.array(res["detections"])
    hit = 0
    for p in ps[:60]:
        dd = np.hypot(det[:, 0] + ox - (p["x_nm"]) + 0 * oy, det[:, 1] - (p["y_nm"]) + oy * 0)
        dd = np.hypot(det[:, 0] + ox - p["x_nm"], det[:, 1] + oy - p["y_nm"])
        i = dd.argmin()
        if dd[i] < 60:
            hit += 1
            print("true D %.0f asp %.1f -> det eqd %.0f asp %.1f dist %.0f" % (p["equivalent_diameter_nm"], skills._aspect(p), det[i, 2], det[i, 3], dd[i]))
    print("hit", hit, "of", min(60, len(ps)), "n true", len(ps), "ndet", len(det))
