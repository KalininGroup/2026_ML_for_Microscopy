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
    mag = min(o.magnification.available_values, key=lambda v: abs(v.nominal - 8300))
    o.magnification.value = mag
    o.intensity = 0.707
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    print("objective: insertion", mech.insertion_state, "enabled", mech.is_enabled, "retractable", mech.is_retractable)
    print("metrics keys", list(sk.metrics(m).keys()))

    def measure(tag, exp=0.5):
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, exp)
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
        print(tag, "mean %.0f" % a.mean(), "mad %.4f" % mad, "dt %.1f" % (time.time() - t0),
              "mean z at wanted %.2f" % zs.mean(), [(lo, round(float(zs[(dd >= lo) & (dd < hi)].mean()), 2), int(((dd >= lo) & (dd < hi)).sum())) for lo, hi in ((20, 30), (30, 45), (45, 60))])
        return a

    for ap_i in (0, 1, 2):
        try:
            mech.insert()
            aps = mech.apertures
            mech.aperture = aps[ap_i]
            print("objApertureOffset_mrad", sk.metrics(m)["objApertureOffset_mrad"], "pos", mech.position)
            print("inserted", aps[ap_i].diameter, "state", mech.insertion_state)
        except Exception as e:
            print("insert err", repr(e)[:200])
            continue
        tdf = sk.metrics(m)["defocus_nm"]
        f.defocus = f.defocus - (tdf - 0.0) * 1e-9
        a = measure("obj aperture %d um, mean level" % aps[ap_i].diameter, 1.0)
        np.save(LAB + "t3e2_ap%d.npy" % ap_i, a.astype(np.float32))
        mech.retract()
