import sys, time, json, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
OUT = "results/factory_runs/1217-223050_smoke/lab/tem_autofocus/"
sk = bench()

def snap(m, n=512, exp=0.2):
    return m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exp).data.astype(float)

with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "tem_autofocus", 5)
    xs = np.arange(-4.0, 4.01, 0.5)
    cv = np.zeros((len(xs), len(xs)))
    t0 = time.time()
    for i, y in enumerate(xs):
        for j, x in enumerate(xs):
            m.specimen.stage.absolute_move(StagePosition(x=x * 1e-6, y=y * 1e-6, a=0.0, b=0.0))
            a = snap(m)
            cv[i, j] = a.std() / a.mean()
    print("time", time.time() - t0)
    np.save(OUT + "exp6_cv.npy", cv)
    print("rows y=-4..4, cols x=-4..4 step 0.5; '.'=featureless (cv<0.03)")
    for i, y in enumerate(xs):
        print("y=%5.1f " % y + "".join("." if c < 0.03 else "#" for c in cv[i]))
