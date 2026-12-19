import sys, json, pickle, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

CAM = CameraType.BM_CETA
sk = bench()
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
seeds = [int(s) for s in sys.argv[1:]]
exposure = 2.0
offs = [-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        df0 = float(m.optics.focusing.tem.defocus)
        m.optics.intensity = 0.6
        out = []
        for o in offs:
            t0 = time.time()
            m.optics.focusing.tem.defocus = df0 + o * 1e-6
            im = m.acquisition.acquire_camera_image(CAM, 1024, exposure)
            d = np.asarray(im.data, dtype=np.float32)
            px = float(im.metadata.binary_result.pixel_size.x)
            mt = sk.metrics(m)
            out.append(dict(off=o, img=d, px=px, true_df=mt["defocus_nm"], dt=time.time() - t0))
            print(seed, "off %.1f um true_df %.1f nm mean %.0f std %.1f dt %.2f" % (o, mt["defocus_nm"], d.mean(), d.std(), time.time() - t0), flush=True)
        cx, cy = truth["centre_nm"]
        ox, oy = truth["offset_nm"]
        allp = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        pickle.dump(dict(series=out, truth=truth, params=params, allp=allp, df0=df0), open(OUT + "df_seed%d.pkl" % seed, "wb"))
