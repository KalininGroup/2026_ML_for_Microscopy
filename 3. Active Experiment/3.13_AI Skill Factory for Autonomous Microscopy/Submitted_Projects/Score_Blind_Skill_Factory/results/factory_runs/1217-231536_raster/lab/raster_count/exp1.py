import json, math, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage import io as skio

LAB = "<repo>/results/factory_runs/1217-231536_raster/lab/raster_count/"
sk = bench()
seed = 7
with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", seed)
    print("params", params)
    mags = [v.nominal for v in m.optics.magnification.available_values]
    print("mags", mags)
    print("cur mag", m.optics.magnification.value.nominal if hasattr(m.optics.magnification.value, "nominal") else m.optics.magnification.value)
    st = m.specimen.stage.position
    print("stage", st.x * 1e9, st.y * 1e9)
    print("metrics defocus", sk.metrics(m)["defocus_nm"])
    cfg = m.service.autoscript.server.configuration
    n_true = len(sk._particles("Au_on_holey_carbon", *params["region_nm"]))
    print("n_true", n_true)
    ps = sk._particles("Au_on_holey_carbon", *params["region_nm"])
    d = np.array([p["equivalent_diameter_nm"] for p in ps])
    print("diam percentiles", np.percentile(d, [0, 10, 25, 50, 75, 90, 100]))
    for size in (1024, 2048):
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, 0.5)
        dt = time.time() - t0
        a = img.data.astype(float)
        px = img.metadata.binary_result.pixel_size.x
        print("size", size, "shape", a.shape, "px(m)", px, "FOV nm", px * a.shape[1] * 1e9, "dt", dt, "mean/std", a.mean(), a.std())
        lo, hi = np.percentile(a, [0.5, 99.5])
        skio.imsave(LAB + f"exp1_{size}.png", (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), check_contrast=False)
        print("mtruth last", json.dumps(json.loads(cfg.get_value("twin.mtruth"))["last"], default=str)[:600])
    # stage position cmd vs actual
    from autoscript_tem_microscope_client.structures import StagePosition
    st0 = m.specimen.stage.position
    m.specimen.stage.absolute_move(StagePosition(x=st0.x + 500e-9, y=st0.y))
    st1 = m.specimen.stage.position
    print("moved 500nm; reported dx", (st1.x - st0.x) * 1e9, "dy", (st1.y - st0.y) * 1e9)
