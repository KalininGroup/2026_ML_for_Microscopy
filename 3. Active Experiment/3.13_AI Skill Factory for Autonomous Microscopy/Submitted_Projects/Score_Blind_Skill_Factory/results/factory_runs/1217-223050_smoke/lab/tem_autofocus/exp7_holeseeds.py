import sys, time, json, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
OUT = "results/factory_runs/1217-223050_smoke/lab/tem_autofocus/"
sk = bench()

def snap(m, n=512, exp=0.1):
    return m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exp).data.astype(float)

with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "tem_autofocus", 5)
    out = []
    for seed in range(1, 500):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-2e-6, 2e-6); y = rng.uniform(-2e-6, 2e-6)
        m.specimen.stage.absolute_move(StagePosition(x=x, y=y, a=0.0, b=0.0))
        a = snap(m)
        cv = a.std() / a.mean()
        out.append((seed, x * 1e6, y * 1e6, cv))
        if cv < 0.035:
            print("seed %d (%.2f, %.2f) um cv=%.3f" % (seed, x * 1e6, y * 1e6, cv), flush=True)
    np.save(OUT + "exp7_cv.npy", np.array(out))
    cvs = np.array([o[3] for o in out])
    print("n featureless(<0.03)=%d of %d; cv quantiles %s" % ((cvs < 0.03).sum(), len(cvs), np.round(np.quantile(cvs, [0, .01, .05, .5, .95]), 3)))
