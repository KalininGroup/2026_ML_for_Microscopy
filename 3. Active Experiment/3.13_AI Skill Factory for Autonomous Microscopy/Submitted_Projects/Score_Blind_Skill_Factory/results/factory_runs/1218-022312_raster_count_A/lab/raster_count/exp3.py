import numpy as np, json, sys
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
OUT = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
sk = bench()
S = sk
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=27) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "raster_count", seed)
        x0, y0, x1, y1 = params["region_nm"]
        p = m.specimen.stage.position
        ox, oy = truth["offset_nm"]
        print(seed, "region", params["region_nm"], "start stage", p.x*1e9, p.y*1e9, "offset", ox, oy)
        m.specimen.stage.absolute_move(StagePosition(x=(x0+x1)/2e9, y=(y0+y1)/2e9))
        q = m.specimen.stage.position
        o = m.optics
        o.intensity = o.intensity + 0.12
        f = o.focusing.tem
        f.defocus = f.defocus + 3e-6
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 2.0)
        d = np.array(img.data, float)
        cx, cy = json.loads(S._cfg(m).get_value("twin.mtruth"))["last"]["centre_nm"]
        print("  readout after move", q.x*1e9, q.y*1e9, "true centre", cx, cy, "region centre in true", (x0+x1)/2+ox, (y0+y1)/2+oy)
        # true particles in image pixel coords (frame = true; px relative to the true image centre)
        ps = S._particles("Au_on_holey_carbon", cx-1600, cy-1600, cx+1600, cy+1600)
        px = img.metadata.binary_result.pixel_size.x*1e9
        pts = np.array([[(pp["x_nm"]-cx)/px + 512, (pp["y_nm"]-cy)/px + 512, pp["equivalent_diameter_nm"]] for pp in ps])
        n_true = len(S._particles("Au_on_holey_carbon", x0+ox, y0+oy, x1+ox, y1+oy))
        print("  n in frame", len(ps), "n true region", n_true, "diam pct", np.percentile(pts[:, 2], [5, 25, 50, 75, 95]))
        np.save(OUT + "e3_%d_img.npy" % seed, d.astype(np.float32))
        np.save(OUT + "e3_%d_truth.npy" % seed, pts)
        np.save(OUT + "e3_%d_meta.npy" % seed, np.array([cx, cy, x0, y0, x1, y1, ox, oy, q.x*1e9, q.y*1e9, px]))
