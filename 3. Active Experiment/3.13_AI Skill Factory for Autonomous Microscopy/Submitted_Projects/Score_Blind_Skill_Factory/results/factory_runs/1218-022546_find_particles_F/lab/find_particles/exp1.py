import sys, math
import numpy as np
sys.path.insert(0, '<repo>')
from factory.twin import twin, bench
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
OUT = '<repo>/results/factory_runs/1218-022546_find_particles_F/lab/find_particles/'
seed = int(sys.argv[1])
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth, sk.metrics(m)["defocus_nm"])
    m.optics.intensity = 0.577
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    p = m.specimen.stage.position
    print("stage", p.x * 1e9, p.y * 1e9)
    fig, axs = plt.subplots(1, 4, figsize=(24, 6))
    from mlm3 import skills
    ps = skills._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    for ax, df in zip(axs, (-3.0, -1.0, -0.3, 0.0)):
        m.optics.focusing.tem.defocus = df * 1e-6
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0)
        d = np.asarray(im.data, float)
        px = float(im.metadata.binary_result.pixel_size.x) * 1e9
        print(df, px, d.mean(), d.std() / d.mean(), sk.metrics(m)["defocus_nm"])
        ax.imshow(d, cmap="gray", vmin=np.percentile(d, 1), vmax=np.percentile(d, 99))
        ax.set_title("df %.1f" % df)
        for q in ps:
            x = (q["x_nm"] - (cx + ox)) / px
            y = (q["y_nm"] - (cy + oy)) / px
            # unknown orientation: just print some
        if df == -3.0:
            for q in ps[:5]:
                print(q["x_nm"] - cx - ox, q["y_nm"] - cy - oy, q["equivalent_diameter_nm"], q["size_nm"], q.get("material"))
    plt.savefig(OUT + "exp1_%d.png" % seed, dpi=60)
