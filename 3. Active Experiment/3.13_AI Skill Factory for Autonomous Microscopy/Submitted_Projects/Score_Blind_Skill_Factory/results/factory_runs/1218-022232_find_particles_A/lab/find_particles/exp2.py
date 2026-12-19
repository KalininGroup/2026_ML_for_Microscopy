import sys, json, numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
sk = bench()
seed = 55
with twin(slot=23) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    i0 = m.optics.intensity
    m.optics.intensity = i0 * 0.7
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0)
    d = np.array(img.data, float)
    last = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
    print({k: v for k, v in last.items() if k != "objects"})
    objs = last["objects"]
    print(objs.keys())
    ps = objs["particles"]
    print(len(ps))
    c = np.array(last["centre_nm"])
    P = np.array([[p["x_nm"], p["y_nm"]] for p in ps]) - c
    D = np.array([p["equivalent_diameter_nm"] for p in ps])
    np.save(LAB + "lastP.npy", P); np.save(LAB + "lastD.npy", D); np.save(LAB + "last_img.npy", d)
    print(P[:5], D[:5])
    px = 2.936
    g = ndi.gaussian_filter(d, 2) / ndi.gaussian_filter(d, 40)
    sel = D > 25
    for sw in (0, 1):
        for sx in (1, -1):
            for sy in (1, -1):
                u = P[sel, 0] if not sw else P[sel, 1]
                v = P[sel, 1] if not sw else P[sel, 0]
                cc = 512 + sx * u / px
                rr = 512 + sy * v / px
                ok = (cc > 5) & (cc < 1018) & (rr > 5) & (rr < 1018)
                print(sw, sx, sy, ok.sum(), ndi.map_coordinates(g, [rr[ok], cc[ok]], order=1).mean())
    m.optics.intensity = i0
