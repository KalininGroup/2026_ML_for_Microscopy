import math, numpy as np, importlib.util
from PIL import Image
from scipy.ndimage import gaussian_filter
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition
sk = bench()
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-022112_eucentric_height_A/loop1/eucentric_height/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = "results/factory_runs/1218-022112_eucentric_height_A/lab/eucentric_height/"
with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "eucentric_height", 3)
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(v.nominal - 7300))
    m.optics.intensity = 0.257
    ims = []
    for a in (-6, 6):
        m.specimen.stage.absolute_move(StagePosition(a=math.radians(a)))
        im, px = mod._grab(m, 512, 1.0)
        ims.append(im)
        g = gaussian_filter(im, 2) - gaussian_filter(im, 25)
        Image.fromarray((np.clip((g - np.percentile(g, 1)) / (np.percentile(g, 99) - np.percentile(g, 1)), 0, 1) * 255).astype(np.uint8)).save(D + "u_a%d.png" % a)
    a, b = ims
    print("raw corr", np.corrcoef(a.ravel(), b.ravel())[0, 1], a.mean(), a.std())
    print(mod._shift(a, b), "expected px", 10.42e-6 * 2 * math.sin(math.radians(6)) / px)
    # peak list
    A, B = np.fft.fft2(mod._prep(a)), np.fft.fft2(mod._prep(b))
    R = B * np.conj(A); R /= np.abs(R) + 1e-12
    c = np.real(np.fft.ifft2(R))
    idx = np.argsort(c.ravel())[::-1][:6]
    for i in idx:
        y, x = np.unravel_index(i, c.shape); print(y if y < 256 else y - 512, x if x < 256 else x - 512, c[y, x])
