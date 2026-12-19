import sys, json, time, importlib.util, numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
spec = importlib.util.spec_from_file_location("sk_try1", "results/factory_runs/1217-223050_smoke/round1/tem_autofocus/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()

def stats(a):
    hp = a - ndi.gaussian_filter(a, 10)
    hp = hp[16:-16, 16:-16]
    r1x = np.corrcoef(hp[:, :-1].ravel(), hp[:, 1:].ravel())[0, 1]
    r1y = np.corrcoef(hp[:-1].ravel(), hp[1:].ravel())[0, 1]
    # white-noise level from the highest-frequency band (pixel differences) vs smoothed std
    noise = np.std(np.diff(hp, axis=1)) / np.sqrt(2)
    sm = ndi.gaussian_filter(hp, 3)[8:-8, 8:-8].std()
    sm_white = noise / (2 * np.sqrt(np.pi) * 3)
    return r1x, r1y, sm / sm_white, a.std() / a.mean()

with twin(slot=11) as port:
    m = sk.connect(port)
    t0 = (0.0, 0.0)
    for seed in range(1, 15):
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2).data.astype(float)
        r1x, r1y, sr, cv = stats(a)
        print("seed %2d  r1x %.3f r1y %.3f  smooth/white %.2f  cv %.4f" % (seed, r1x, r1y, sr, cv), flush=True)
        if seed < 14:
            mod.run(m, **params)
