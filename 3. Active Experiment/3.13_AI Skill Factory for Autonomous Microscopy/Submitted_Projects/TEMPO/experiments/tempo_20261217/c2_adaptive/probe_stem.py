"""FACTORY-SIDE feasibility probe (development only, reads twin truth): can a STEM Ronchigram disc expose the C2
aperture offset independently of the TEM intensity-shift configuration?
usage: python probe_stem.py MLM3_DIR PORT SEEDS"""
import json, sys, time
import numpy as np
sys.path.insert(0, sys.argv[1])
from mlm3 import skills as S
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType, OpticalMode
m = S.connect(int(sys.argv[2]))
cfg = S._cfg(m)
def disc_centre(a, px):
    a = a.astype(float); base, high = np.percentile(a, [10, 99.9])
    w = a > base + .5 * (high - base)
    c = np.argwhere(w).mean(0) - (np.array(a.shape) - 1) / 2
    return (c[::-1] * px).tolist(), float(w.mean())
out = []
for seed in [int(s) for s in sys.argv[3].split(",")]:
    S.prepare(m, "center_c2_aperture", seed)
    mt = S.metrics(m)
    ap = m.optics.aperture_mechanisms.C2
    p0 = np.array([ap.position.x, ap.position.y])
    row = dict(seed=seed, metrics={k: mt.get(k) for k in mt if k in ("c2Aperture", "rotationCentre", "intensityWalk_nm", "c2LensOffAxis_um", "beamShift", "projector", "diffShift")}, allkeys=sorted(mt), p0=p0.tolist(), pts=[])
    try:
        m.optics.optical_mode = OpticalMode.STEM
        try: m.optics.paused_scan_beam_position = Point(0.5, 0.5)
        except Exception as e: row["park_err"] = repr(e)[:200]
        for d in ([0, 0], [2e-6, 0], [0, 2e-6], [-2e-6, -2e-6]):
            ap.position = Point(x=float(p0[0] + d[0]), y=float(p0[1] + d[1]))
            t = time.time()
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, .2)
            px = im.metadata.binary_result.pixel_size.x
            c, frac = disc_centre(im.data, px)
            row["pts"].append(dict(d_um=[d[0] * 1e6, d[1] * 1e6], centre=c, frac=frac, px=px, metric=S.metrics(m)["c2Aperture"], s=time.time() - t))
    except Exception as e:
        row["error"] = repr(e)[:400]
    finally:
        try: m.optics.optical_mode = OpticalMode.TEM
        except Exception as e: row["restore_err"] = repr(e)[:200]
        ap.position = Point(x=float(p0[0]), y=float(p0[1]))
    out.append(row)
print(json.dumps(out, indent=1))
