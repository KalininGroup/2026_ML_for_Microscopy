"""Exp 1: can a lower magnification cover the +-3 um box in one image?  Flood, underfocus, compare 20 kx and lower mags."""
import json
import sys
import time
import importlib.util
import numpy as np
from PIL import Image

sys.path.insert(0, "<repo>")
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk1", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop2/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

def save(a, name):
    lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
    b = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    Image.fromarray((255 * b).astype(np.uint8)).save(LAB + name)

sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 283
with twin(slot=31) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params, "truth", truth)
    cfg = m.service.autoscript.server.configuration
    mags = list(m.optics.magnification.available_values)
    print("mags", [v.nominal for v in mags])
    cur = m.optics.magnification.value
    print("current mag", cur, getattr(cur, "nominal", None))
    o = m.optics
    f = o.focusing.tem
    I0 = float(o.intensity)
    d0 = float(f.defocus)
    t = time.time()
    I1, u = S._flood(m, I0, [])
    print("flood", I1, u, time.time() - t)
    f.defocus = d0 - 2000e-9
    t = time.time()
    a, px = S._grab(m, 1024, 1.5)
    print("20kx 1024 1.5s: px", px, "time", time.time() - t, "median", np.median(a))
    save(a, "e1_20k.png")
    print("mtruth", str(json.loads(cfg.get_value("twin.mtruth")).get("last"))[:600])
    np.save(LAB + "e1_20k.npy", a)
    for nom in (8300, 11000, 7300):
        cand = [v for v in mags if v.nominal == nom]
        if not cand:
            print("no mag", nom)
            continue
        m.optics.magnification.value = cand[0]
        for I in (I1, I1 + 0.1, I1 + 0.2, I1 + 0.3):
            pass
        for I in (I1, I1 + 0.1, I1 + 0.2, I1 + 0.3):
            if I > 0.98:
                continue
            o.intensity = float(I)
            t = time.time()
            a2, px2 = S._grab(m, 1024, 0.5)
            u2, med = S._uniformity(a2)
            print("mag", nom, "I", I, "px", px2, "uniformity %.2f median %.0f" % (u2, med), "time %.1f" % (time.time() - t))
            save(a2, "e1_%dk_I%.2f.png" % (nom // 1000, I))
        print("mtruth", str(json.loads(cfg.get_value("twin.mtruth")).get("last"))[:600])
    m.optics.magnification.value = cur
    print("metrics", sk.metrics(m))
