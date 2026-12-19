import sys, json, numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1])
with twin(slot=23) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    i0 = m.optics.intensity
    p0 = m.specimen.stage.position
    x0, y0 = p0.x * 1e9, p0.y * 1e9
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    print("n particles all", len(ps), "p0", x0, y0, "ox", ox, oy)
    for f in (1.0, 0.7):
        m.optics.intensity = i0 * f
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0)
        d = np.array(img.data, float)
        px = img.metadata.binary_result.pixel_size.x * 1e9
        print("f", f, "px", px, d.mean(), d.min(), d.max())
        np.save(LAB + "img_%d_%.1f.npy" % (seed, f), d)
    # truth positions in skill frame relative to p0 (nm)
    P = np.array([[p["x_nm"] - ox - x0, p["y_nm"] - oy - y0] for p in ps])
    D = np.array([p["equivalent_diameter_nm"] for p in ps])
    np.save(LAB + "truthP_%d.npy" % seed, P)
    np.save(LAB + "truthD_%d.npy" % seed, D)
    m.optics.intensity = i0
    # darkness at truth for 8 transforms
    g = ndi.gaussian_filter(d, 1.5)
    g = g / ndi.gaussian_filter(d, 40)
    res = []
    for sw in (0, 1):
        for sx in (1, -1):
            for sy in (1, -1):
                u = P[:, 0] if not sw else P[:, 1]
                v = P[:, 1] if not sw else P[:, 0]
                c = 512 + sx * u / px
                r = 512 + sy * v / px
                ok = (c > 5) & (c < 1018) & (r > 5) & (r < 1018)
                val = ndi.map_coordinates(g, [r[ok], c[ok]], order=1).mean() if ok.sum() else 9
                res.append((val, sw, sx, sy, ok.sum()))
    for r in sorted(res):
        print(r)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(ndi.gaussian_filter(d, 1.5), cmap="gray")
    plt.savefig(LAB + "img_%d.png" % seed)
