import sys, json, time, importlib.util, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
spec = importlib.util.spec_from_file_location("sk_try1", "results/factory_runs/1217-223050_smoke/round1/tem_autofocus/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
SKIP = {"fullsim", "stageTilt_deg"}
with twin(slot=11) as port:
    m = sk.connect(port)
    d = m.optics.deflectors
    for seed in range(1, 15):
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        p = m.specimen.stage.position
        a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2).data.astype(float)
        last = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
        mt = sk.metrics(m)
        c = last["centre_nm"]
        print("seed %2d stage (%.0f,%.0f) centre (%.0f,%.0f) off (%.0f,%.0f) nm | cv %.4f | beam_tilt %s beam_shift %s img_shift %s | drift %s thermal %s htDrift %s intWalk %.0f" % (
            seed, p.x * 1e9, p.y * 1e9, c[0], c[1], c[0] - p.x * 1e9, c[1] - p.y * 1e9, a.std() / a.mean(),
            d.beam_tilt, d.beam_shift, d.image_shift, mt["drift_nm"], mt["thermal_nm"], mt["htDrift_ppm"], mt["intensityWalk_nm"]), flush=True)
        if seed < 14:
            mod.run(m, **params)
