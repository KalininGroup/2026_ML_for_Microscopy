import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
OUT = "<repo>/results/factory_runs/1218-022252_find_particles_B/lab/find_particles/"
with twin(slot=25) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 398)
    print(params, truth)
    m.optics.magnification.value = min(m.optics.magnification.available_values, key=lambda v: abs(v.nominal - 20000))
    m.optics.intensity = 0.6
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
    fig, ax = plt.subplots(2, 2, figsize=(14, 14))
    for a, df in zip(ax.ravel(), (-3.0, -1.0, -0.3, 0.5)):
        m.optics.focusing.tem.defocus = df * 1e-6
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 4.0)
        d = np.asarray(im.data, float); px = float(im.metadata.binary_result.pixel_size.x) * 1e9
        print(df, px, d.mean())
        sub = d[300:800, 300:800]
        a.imshow(sub, cmap="gray", vmin=np.percentile(sub, 1), vmax=np.percentile(sub, 99)); a.set_title(str(df))
        if df == -3.0:
            p = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
            import json
            print(json.dumps(p[:3], default=float))
            for q in p:
                c = (q["x_nm"] - (cx + ox)) / px + 512 - 300; r = (q["y_nm"] - (cy + oy)) / px + 512 - 300
                s = q["size_nm"]
                print(q.get("kind"), s, q["equivalent_diameter_nm"], c, r) if False else None
    plt.savefig(OUT + "exp1.png", dpi=60)
