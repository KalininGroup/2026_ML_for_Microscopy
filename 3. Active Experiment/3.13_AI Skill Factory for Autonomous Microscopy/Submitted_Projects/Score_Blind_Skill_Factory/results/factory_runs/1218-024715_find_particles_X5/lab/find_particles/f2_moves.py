"""Experiment f2: tile 0 plus a list of stage moves per seed; save images and the twin's true centre for each."""
import json, sys, math
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
seeds = [int(s) for s in sys.argv[1:]]
MOVES = [(1500, 0), (0, 1500), (-1500, 0), (0, -1500), (2400, 2400), (500, 0), (0, 500), (1500, 0)]
sk = bench()
with twin(slot=21) as port:
    m = sk.connect(port)
    cfg = sk._cfg(m)
    o = m.optics
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        st = m.specimen.stage
        p0 = st.position
        sx0, sy0 = p0.x * 1e9, p0.y * 1e9
        inten0 = float(o.intensity)
        inten = inten0
        for _ in range(14):
            d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1).data.astype(float)
            k = 32
            corners = min(d[:k, :k].mean(), d[:k, -k:].mean(), d[-k:, :k].mean(), d[-k:, -k:].mean())
            if corners > 0.8 * np.percentile(ndi.uniform_filter(d, 9), 98):
                break
            inten += 0.03
            o.intensity = inten
        o.intensity = inten + 0.02
        foc = o.focusing.tem
        foc.defocus = foc.defocus - 4000e-9
        rec = {"seed": seed, "truth": truth, "params": params, "sx0": sx0, "sy0": sy0, "tiles": []}
        for i, (dx, dy) in enumerate(MOVES):
            if (dx, dy) != (0, 0) or i == 0:
                st.absolute_move(StagePosition(x=(sx0 + dx) * 1e-9, y=(sy0 + dy) * 1e-9))
            else:
                st.absolute_move(StagePosition(x=sx0 * 1e-9, y=sy0 * 1e-9))
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 3.0)
            mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
            pos = m.specimen.stage.position
            np.save(LAB + "f2_%d_%d.npy" % (seed, i), img.data.astype(float))
            rec["tiles"].append({"cmd": [dx, dy], "readback": [pos.x * 1e9, pos.y * 1e9], "true_centre": mt["centre_nm"],
                                 "px": float(img.metadata.binary_result.pixel_size.x) * 1e9})
            if i == 0:
                rec["objects"] = mt["objects"]["particles"]
            print(seed, i, rec["tiles"][-1], flush=True)
        # tile 0 at start (taken last so that the first moves start from the true start): do it first instead
        st.absolute_move(StagePosition(x=sx0 * 1e-9, y=sy0 * 1e-9))
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 3.0)
        mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
        np.save(LAB + "f2_%d_start.npy" % seed, img.data.astype(float))
        rec["start"] = {"true_centre": mt["centre_nm"], "objects": mt["objects"]["particles"]}
        json.dump(rec, open(LAB + "f2_%d.json" % seed, "w"), default=float)
