import json, math, time, sys
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from PIL import Image
LAB = "results/factory_runs/1218-010504_find_particles/lab/find_particles/"
sk = bench()
seed = 7


def save(d, name, crop=None):
    if crop is not None:
        d = d[crop[0]:crop[1], crop[2]:crop[3]]
    lo, hi = np.percentile(d, [0.5, 99.5])
    Image.fromarray((np.clip((d - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)).save(LAB + name)


def grab(m, n=1024, t=0.2):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return img.data.astype(float), img.metadata.binary_result.pixel_size.x * 1e9


with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    print("start intensity", o.intensity, "spot", o.spot_size_index)
    for inten in (0.457138, 0.55, 0.65, 0.8, 0.95, 0.3):
        o.intensity = inten
        d, px = grab(m, 512, 0.1)
        bright = d > 0.5 * np.percentile(d, 99)
        area = bright.sum()
        print("int %.3f readback %.3f mean %.0f p99 %.0f p1 %.0f bright_frac %.3f eqdiam_nm %.0f" % (
            inten, o.intensity, d.mean(), np.percentile(d, 99), np.percentile(d, 1), area / d.size,
            2 * math.sqrt(area / math.pi) * px))
        save(d, "s7_int%.2f.png" % inten)
    # best intensity so far: look at 1024 image at a wider beam
    o.intensity = 0.8
    d, px = grab(m, 1024, 0.2)
    print("1024 at 0.8: mean", d.mean(), "std", d.std(), "px", px)
    save(d, "s7_int0.8_1024.png")
    # defocus sweep
    f = o.focusing.tem
    f0 = f.defocus
    for dz in (-1.0e-6, 0.0, 1.0e-6):
        f.defocus = f0 + dz
        d, px = grab(m, 1024, 0.2)
        c = d[300:700, 300:700]
        print("defocus", dz, "std/mean", c.std() / c.mean())
        save(d, "s7_df%+.0fnm.png" % (dz * 1e9), (300, 700, 300, 700))
    f.defocus = f0
    print("metrics defocus_nm", sk.metrics(m)["defocus_nm"])
