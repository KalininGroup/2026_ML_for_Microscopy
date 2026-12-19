import math, time, sys
import numpy as np
sys.path.insert(0, "results/factory_runs/1217-231436_eucentric/lab/eucentric_height")
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from helpers import xshift, grab, set_mag

sk = bench()
OUT = "results/factory_runs/1217-231436_eucentric/lab/eucentric_height/"
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 228
MAG = 28500


def tilt(m, deg):
    m.specimen.stage.absolute_move(StagePosition(a=math.radians(deg)))
    return math.degrees(m.specimen.stage.position.a)


def pair(m, alpha, first_neg=True):
    order = (-alpha, alpha) if first_neg else (alpha, -alpha)
    ims = {}
    ang = {}
    for a in order:
        ang[a] = tilt(m, a)
        ims[a], px = grab(m)
    return ims[-alpha], ims[alpha], ang, px


with twin(slot=13) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "eucentric_height", SEED)
    z0 = m.specimen.stage.position.z
    print("seed", SEED, "z0 um", z0 * 1e6, "e0", sk.metrics(m)["eucentricZ_um"])
    set_mag(m, MAG)
    print("mag", m.optics.magnification.value.nominal, "intensity", m.optics.intensity)
    m.optics.intensity = 0.25
    im, px = grab(m)
    print("px nm", px * 1e9, "mean", im.mean(), "std", im.std(), "max", im.max())
    plt.imsave(OUT + "e4_z0.png", im, cmap="gray")
    first = True
    t0 = time.time()
    for dz in (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, -10, -20):
        m.specimen.stage.absolute_move(StagePosition(z=z0 + dz * 1e-6))
        e = sk.metrics(m)["eucentricZ_um"]
        row = []
        for alpha in (0.3, 1.0):
            a, b, ang, px = pair(m, alpha, first_neg=first)
            first = not first
            sh, pk = xshift(a, b)
            sd = math.sin(math.radians(ang[alpha])) - math.sin(math.radians(ang[-alpha]))
            row.append("a=%.1f S=(%7.2f,%7.2f) pk=%.3f S/(sd*e)=%.1f" % (alpha, sh[0], sh[1], pk, sh[1] / (sd * e) if abs(e) > 0.5 else float('nan')))
            if alpha == 1.0 and dz in (0, 40, 80):
                fig, ax = plt.subplots(1, 2, figsize=(8, 4))
                ax[0].imshow(a, cmap="gray"); ax[1].imshow(b, cmap="gray")
                fig.savefig(OUT + "e4_pair_dz%d.png" % dz, dpi=60)
                plt.close(fig)
        tilt(m, 0.0)
        # blur metric at tilt 0
        im, px = grab(m)
        g = gaussian_filter(im, 1) - gaussian_filter(im, 3)
        print("dz=%4d e=%8.3f | %s | hf_std=%.3f t=%.1f" % (dz, e, " | ".join(row), g.std(), time.time() - t0), flush=True)
