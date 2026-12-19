import json, math, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "results/factory_runs/1218-022506_find_particles_D/lab/find_particles/"
sk = bench()
with twin(slot=33) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 458)
    print(params, truth)
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 1500, cy - 1500, cx + 1500, cy + 1500)
    print(len(ps)); print(ps[0]); print(ps[1])
    from collections import Counter
    print(Counter((p.get("material"), round(p["equivalent_diameter_nm"]/20)*20, round(sk._aspect(p))) for p in ps).most_common(30))
    fig, axs = plt.subplots(1, 3, figsize=(24, 8))
    for ax, df in zip(axs, (-3e-6, -1e-6, 0.0)):
        m.optics.focusing.tem.defocus = m.optics.focusing.tem.defocus * 0 + df
        m.optics.intensity = 0.58
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0)
        d = np.asarray(im.data, float)
        px = float(im.metadata.binary_result.pixel_size.x) * 1e9
        print(df, px, d.mean(), d.std())
        ax.imshow(d, cmap="gray", vmin=np.percentile(d, 1), vmax=np.percentile(d, 99))
        p0 = m.specimen.stage.position
        mt = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
        print(mt.keys() if isinstance(mt, dict) else mt)
    fig.savefig(LAB + "e1.png", dpi=50)
