import json, math, time, sys
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import warnings
warnings.filterwarnings("ignore")

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 51
targets = [float(a) for a in sys.argv[2:]] or [8000.0, 6000.0]


def grab(m, size, t):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(size), float(t))
    return np.asarray(img.data, float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def lit(d):
    hi = float(np.percentile(d, 99))
    return float(np.mean(ndi.uniform_filter(d, 3) > 0.3 * hi))


with twin(slot=25) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    mags = list(m.optics.magnification.available_values)
    print("mags", [v.nominal for v in mags])
    print("cur mag", m.optics.magnification.value, "intensity", m.optics.intensity)
    try:
        print("beam_diameter", m.optics.beam_diameter)
    except Exception as e:
        print("bd err", e)
    cur = m.optics.magnification.value
    for tg in targets:
        v = min(mags, key=lambda q: abs(math.log(q.nominal / tg)))
        m.optics.magnification.value = v
        print("== set mag", v.nominal)
        i0 = float(m.optics.intensity)
        cur_i = i0
        for k in range(40):
            d, px = grab(m, 256, 0.1)
            f = lit(d)
            print("  I=%.3f lit=%.3f px=%.2f mean=%.1f" % (cur_i, f, px, d.mean()))
            if f >= 0.985:
                break
            cur_i -= 0.02
            if cur_i < 0.02:
                break
            m.optics.intensity = cur_i
        for size, t in ((2048, 0.5),):
            t0 = time.time()
            d, px = grab(m, size, t)
            dt = time.time() - t0
            last = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
            print("  img", size, "px", px, "time %.1f" % dt, "mean", d.mean(), "std", d.std(), {k: v for k, v in last.items() if k != "objects"})
            np.save(LAB + "A_s%d_m%d_%d.npy" % (seed, v.nominal, size), d)
            json.dump({k: v_ for k, v_ in last.items() if k != "objects"}, open(LAB + "A_s%d_m%d_last.json" % (seed, v.nominal), "w"), default=float)
            print("  objects sample", str(last.get("objects"))[:300])
    # particles in truth frame
    cx, cy = truth["centre_nm"]
    ox, oy = truth["offset_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 5000, cy + oy - 5000, cx + ox + 5000, cy + oy + 5000)
    arr = np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], sk._aspect(p)] for p in ps])
    np.save(LAB + "A_s%d_particles.npy" % seed, arr)
    json.dump({"params": params, "truth": truth}, open(LAB + "A_s%d_meta.json" % seed, "w"), default=float)
    print("n particles", len(ps), ps[0])
