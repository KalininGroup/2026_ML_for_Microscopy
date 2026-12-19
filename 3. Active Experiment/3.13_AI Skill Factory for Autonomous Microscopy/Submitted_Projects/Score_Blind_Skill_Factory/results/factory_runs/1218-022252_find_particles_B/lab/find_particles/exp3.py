import importlib.util, math
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
P = "<repo>/results/factory_runs/1218-022252_find_particles_B/loop3/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("s3", P); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
with twin(slot=25) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 124)
    m.optics.magnification.value = min(m.optics.magnification.available_values, key=lambda v: abs(v.nominal - 20000))
    m.optics.intensity = 0.6
    m.optics.focusing.tem.defocus = -1e-6
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 4.0)
    d = np.asarray(im.data, float); px = float(im.metadata.binary_result.pixel_size.x)
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 1500, cy + oy - 1500, cx + ox + 1500, cy + oy + 1500)
    dets = mod._detect(mod._prep(d), px)
    pxn = px * 1e9
    print(len(dets), len(ps))
    import itertools
    pts = np.array([[(q["x_nm"] - (cx + ox)) / pxn, (q["y_nm"] - (cy + oy)) / pxn] for q in ps])
    D = np.array([[t[0] - 512, t[1] - 512] for t in dets])
    best = (-1,)
    for sw in (0, 1):
        for sx in (1, -1):
            for sy in (1, -1):
                for ang in (-6.2, 0, 6.2):
                    a_ = math.radians(ang); R = np.array([[math.cos(a_), -math.sin(a_)], [math.sin(a_), math.cos(a_)]])
                    q2 = pts[:, ::-1] if sw else pts
                    q2 = (q2 * [sx, sy]) @ R.T
                    n = sum(1 for t in D if np.min(np.hypot(*(q2 - t).T)) < 8)
                    if n > best[0]:
                        best = (n, sw, sx, sy, ang, q2)
    print("best", best[:5])
    q2 = best[5]
    for q, pp in zip(ps, q2):
        if q["shape"] != "rod":
            continue
        dd = np.hypot(*(D - pp).T)
        j = int(np.argmin(dd))
        s_ = q["size_nm"]
        print("true d=%.1f L=%.1f eqd=%.1f" % (s_["d"], s_["L"], q["equivalent_diameter_nm"]), "->", round(float(dd[j]), 1), [round(float(v), 1) for v in dets[j][2:]] if dd[j] < 10 else None)
