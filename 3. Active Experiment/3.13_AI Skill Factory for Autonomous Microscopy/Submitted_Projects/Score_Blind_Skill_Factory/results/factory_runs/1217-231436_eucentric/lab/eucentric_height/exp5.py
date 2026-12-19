import math, time, sys, json
import numpy as np
sys.path.insert(0, "results/factory_runs/1217-231436_eucentric/lab/eucentric_height")
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType
from helpers import set_mag

sk = bench()
OUT = "results/factory_runs/1217-231436_eucentric/lab/eucentric_height/"
MAG = 28500
store = {}
meta = []


def tilt(m, deg):
    m.specimen.stage.absolute_move(StagePosition(a=math.radians(deg)))
    return math.degrees(m.specimen.stage.position.a)


def g(m, n=512, t=0.2):
    t0 = time.time()
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return im.data, float(im.metadata.binary_result.pixel_size.x), time.time() - t0


def collect(m, seed, e_targets, alphas, e0, z0, extra):
    first = True
    for et in e_targets:
        m.specimen.stage.absolute_move(StagePosition(z=z0 + (et - e0) * 1e-6))
        e = sk.metrics(m)["eucentricZ_um"]
        for alpha, n, t in alphas + (extra if et in (-30, 3, 60) else []):
            order = (-alpha, alpha) if first else (alpha, -alpha)
            first = not first
            rec = {"seed": seed, "e": e, "alpha": alpha, "n": n, "t": t}
            for a in order:
                ang = tilt(m, a)
                im, px, dt = g(m, n, t)
                key = "s%d_e%.1f_a%.2f_n%d_t%.2f_%s" % (seed, e, alpha, n, t, "p" if a > 0 else "m")
                store[key] = np.asarray(im).astype(np.uint16)
                rec["ang_" + ("p" if a > 0 else "m")] = ang
                rec["px"] = px
                rec["dt"] = dt
            meta.append(rec)
        tilt(m, 0.0)
        print("seed %d e=%.2f done" % (seed, e), "dt last %.2f" % meta[-1]["dt"], flush=True)


with twin(slot=13) as port:
    m = sk.connect(port)
    for seed, etargets, alphas, extra in (
        (121, (-120, -90, -60, -30, -10, -3, -1, 0, 1, 3, 10, 30, 60, 90, 120),
         [(0.15, 512, 0.2), (0.3, 512, 0.2), (1.0, 512, 0.2), (3.0, 512, 0.2)],
         [(1.0, 256, 0.1), (3.0, 256, 0.1), (1.0, 512, 0.1), (3.0, 512, 0.1)]),
        (7, (-60, 5, 60), [(0.15, 512, 0.2), (1.0, 512, 0.2), (3.0, 512, 0.2)], []),
    ):
        params, truth = sk.prepare(m, "eucentric_height", seed)
        z0 = m.specimen.stage.position.z
        e0 = sk.metrics(m)["eucentricZ_um"]
        print("seed", seed, "z0", z0 * 1e6, "e0", e0, flush=True)
        set_mag(m, MAG)
        m.optics.intensity = 0.25
        collect(m, seed, etargets, alphas, e0, z0, extra)
np.savez_compressed(OUT + "data5.npz", **store)
json.dump(meta, open(OUT + "data5_meta.json", "w"))
print("saved", len(store))
tt = {}
for r in meta:
    tt.setdefault((r["n"], r["t"]), []).append(r["dt"])
for k, v in tt.items():
    print("grab time n=%d t=%.2f: mean %.3f s" % (k[0], k[1], np.mean(v)))
