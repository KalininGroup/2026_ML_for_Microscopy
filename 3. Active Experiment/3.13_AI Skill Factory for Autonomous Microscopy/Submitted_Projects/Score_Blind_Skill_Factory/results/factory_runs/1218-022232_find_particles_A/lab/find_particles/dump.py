import sys, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
sk = bench()
with twin(slot=23) as port:
    m = sk.connect(port)
    for seed in [int(a) for a in sys.argv[1:]]:
        params, truth = sk.prepare(m, "find_particles", seed)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        ps = [p for p in ps if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
              and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
        T = np.array([[p["x_nm"] - ox - cx, p["y_nm"] - oy - cy, p["equivalent_diameter_nm"]] for p in ps])
        i0 = m.optics.intensity
        m.optics.intensity = i0 * 0.85
        x0, y0 = cx, cy
        imgs, cmds = [], []
        step = 1500.0
        for (i, j) in [(0, 0), (1, 0), (0, 1), (-1, 0), (-1, 1), (-1, -1), (0, -1), (1, -1), (1, 1)]:
            cmd = (i * step, j * step)
            m.specimen.stage.absolute_move(StagePosition(x=(x0 + cmd[0]) * 1e-9, y=(y0 + cmd[1]) * 1e-9))
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.5)
            imgs.append(np.array(img.data, float)); cmds.append(cmd)
        np.savez(LAB + "dump_%d.npz" % seed, imgs=np.array(imgs), cmds=np.array(cmds), T=T,
                 size=params["size_nm"], aspect=params["aspect"])
        m.optics.intensity = i0
        m.specimen.stage.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        print(seed, len(T))
