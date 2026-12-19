import json, math, time
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
seed = 193
P = np.array([[-0.9959, 0.09], [-0.09, -0.9959]])
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    f = o.focusing.tem
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"][0] + ox, truth["centre_nm"][1] + oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    want = [p for p in ps if 20 <= p["equivalent_diameter_nm"] <= 60 and ("L" not in p["size_nm"] or p["size_nm"]["L"] / p["size_nm"]["d"] <= 1.6)]
    print("true wanted", len(want))
    try:
        av = o.aperture_mechanisms.get_available()
        print("apertures available", av)
        for name in av:
            try:
                mech = o.aperture_mechanisms.get_mechanism(name)
                print(name, "state", getattr(mech, "state", None), "sel", getattr(mech, "selected_aperture", None))
                try:
                    print("   apertures", [(a.diameter, a.type if hasattr(a, 'type') else None) for a in mech.apertures])
                except Exception as e:
                    print("   no list", repr(e)[:100])
            except Exception as e:
                print(name, "err", repr(e)[:100])
    except Exception as e:
        print("no aperture api", repr(e)[:200])
    mag = min(o.magnification.available_values, key=lambda v: abs(v.nominal - 8300))
    o.magnification.value = mag
    o.intensity = 0.707

    def measure(tag, dz=None):
        if dz is not None:
            tdf = sk.metrics(m)["defocus_nm"]
            f.defocus = f.defocus - (tdf - dz) * 1e-9
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, 0.5)
        a = img.data.astype(float)
        px = float(img.metadata.binary_result.pixel_size.x) * 1e9
        n = a.shape[0]
        g = ndi.gaussian_filter(a, 1.5)
        r = g / ndi.gaussian_filter(a, 40) - 1
        mad = 1.4826 * np.median(np.abs(r - np.median(r)))
        zs, dd = [], []
        for p in want:
            q = np.array([p["x_nm"] - cx, p["y_nm"] - cy])
            qp = -(P @ q) / px
            row, col = (n - 1) / 2 + qp[0], (n - 1) / 2 + qp[1]
            if 5 < row < n - 5 and 5 < col < n - 5:
                zs.append(r[int(round(row)) - 1:int(round(row)) + 2, int(round(col)) - 1:int(round(col)) + 2].mean() / mad)
                dd.append(p["equivalent_diameter_nm"])
        zs, dd = np.array(zs), np.array(dd)
        print(tag, "df %.0f" % sk.metrics(m)["defocus_nm"], "mean %.0f" % a.mean(), "px %.2f" % px, "mad %.4f" % mad, "dt %.1f" % (time.time() - t0),
              "mean z at wanted %.2f" % zs.mean(), [(lo, round(float(zs[(dd >= lo) & (dd < hi)].mean()), 2), int(((dd >= lo) & (dd < hi)).sum())) for lo, hi in ((20, 30), (30, 45), (45, 60))])
        return a

    for dz in (-60.0, 300.0, -300.0, 1000.0):
        a = measure("base dz=%d" % dz, dz)
    np.save(LAB + "t3e1_base.npy", a.astype(np.float32))
