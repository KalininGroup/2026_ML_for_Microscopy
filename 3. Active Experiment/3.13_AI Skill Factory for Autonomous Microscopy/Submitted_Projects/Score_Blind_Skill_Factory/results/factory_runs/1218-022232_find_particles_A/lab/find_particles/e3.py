import json, numpy as np, sys
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sk = bench()
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
with twin(slot=23) as port:
    m = sk.connect(port)
    seed = 7
    params, truth = sk.prepare(m, "find_particles", seed)
    i0 = m.optics.intensity
    m.optics.intensity = i0 * 0.6
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
    P = sk._particles("MgO_Au_ZnO_powder", cx - 1600, cy - 1600, cx + 1600, cy + 1600)
    P = [p for p in P if 20 <= p["equivalent_diameter_nm"] <= 60]
    imgs = {}
    for exp in (0.5, 2.0):
        d = np.array(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, exp).data, float)
        imgs[exp] = d
        print(exp, d.mean(), d.std())
    px = 2.936
    # profile at true particle sites: mean contrast in smoothed image
    d = imgs[2.0]
    g = ndi.gaussian_filter(d, 2) / d.mean()
    print("smooth std", g.std())
    for sgn_name, tf in [("x,y", lambda u, v: (u, v)), ("y,x", lambda u, v: (v, u)),
                         ("-x,y", lambda u, v: (-u, v)), ("x,-y", lambda u, v: (u, -v)),
                         ("-x,-y", lambda u, v: (-u, -v)), ("-y,x", lambda u, v: (-v, u)),
                         ("y,-x", lambda u, v: (v, -u)), ("-y,-x", lambda u, v: (-v, -u))]:
        vals = []
        for p in P:
            u, v = tf((p["x_nm"] - cx) / px, (p["y_nm"] - cy) / px)
            c, r = 512 + u, 512 + v
            if 10 < c < 1013 and 10 < r < 1013:
                vals.append(g[int(round(r)), int(round(c))])
        print(sgn_name, len(vals), np.mean(vals))
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(g, cmap="gray", vmin=0.95, vmax=1.05)
    fig.savefig(LAB + "e3.png", dpi=80)
    for p in P[:6]:
        print(p["population"], p["shape"], p["size_nm"], p["equivalent_diameter_nm"])
    np.save(LAB + "e3_d.npy", d)
