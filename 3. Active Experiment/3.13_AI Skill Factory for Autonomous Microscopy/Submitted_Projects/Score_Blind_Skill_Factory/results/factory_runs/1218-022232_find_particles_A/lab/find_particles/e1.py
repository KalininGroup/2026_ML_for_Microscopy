import json, numpy as np, sys
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sk = bench()
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
with twin(slot=23) as port:
    m = sk.connect(port)
    seed = int(sys.argv[1])
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    print(sk.metrics(m))
    for exp in (0.5, 2.0):
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, exp)
        d = np.array(img.data, float)
        ps = img.metadata.binary_result.pixel_size.x
        print(exp, d.shape, ps, d.mean(), d.std(), np.percentile(d, [1, 50, 99]))
        mt = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
        print({k: (v if k != "objects" else len(v)) for k, v in mt.items()})
        plt.imsave(LAB + "e1_%d_%s.png" % (seed, exp), d, cmap="gray")
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx += ox; cy += oy
    P = sk._particles("MgO_Au_ZnO_powder", cx - 1600, cy - 1600, cx + 1600, cy + 1600)
    print(len(P), P[:3])
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(d, cmap="gray", extent=[cx - ps * 512 * 1e9 if ps < 1e-3 else 0, 0, 0, 0]) if False else ax.imshow(d, cmap="gray")
    pxn = ps * 1e9 if ps < 1e-3 else ps
    for p in P:
        ax.plot(512 + (p["x_nm"] - cx) / pxn, 512 + (p["y_nm"] - cy) / pxn, "g+", ms=8)
    fig.savefig(LAB + "e1_%d_ov.png" % seed)
    print("pxn", pxn)
    print([(p["equivalent_diameter_nm"], p["size_nm"]) for p in P[:5]])
