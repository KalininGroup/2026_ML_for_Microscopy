"""TEM autofocus by the image-contrast minimum (thin specimen: phase contrast vanishes at Gaussian focus).

Coarse-to-fine search of the objective defocus around the current value. The first pass spans ±3.6 µm, wider than
the largest expected start error, and the minimum is refined with a parabola at each level. Vendor AutoScript only."""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Focus the objective lens in TEM imaging by minimising the normalised image contrast; "
                        "coarse-to-fine scan over ±3.6 µm, parabola refinement.",
         "parameters": {"span_um": 7.2, "steps": [13, 7, 7], "shrink": [0.2, 0.25]}}


def _contrast(m, n=512, t=0.2):
    scr = m.detectors.screen
    if str(scr.position) == "Inserted":
        scr.retract()                                   # the Ceta sits below the fluorescent screen
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t).data.astype(float)
    im = im[n // 8:-n // 8, n // 8:-n // 8]
    return im.std() / max(im.mean(), 1e-9)


def _vertex(zs, cs, i):
    if 0 < i < len(zs) - 1:
        y0, y1, y2 = cs[i - 1], cs[i], cs[i + 1]
        den = y0 - 2 * y1 + y2
        if den > 0:
            return float(zs[i] + 0.5 * (y0 - y2) / den * (zs[1] - zs[0]))
    return float(zs[i])


def run(m, span_um=7.2, steps=(13, 7, 7), shrink=(0.2, 0.25)):
    f = m.optics.focusing.tem
    centre, span = float(f.defocus), span_um * 1e-6
    trace = []
    for level, n in enumerate(steps):
        zs = centre + np.linspace(-span / 2, span / 2, n)
        cs = []
        for z in zs:
            f.defocus = float(z)
            cs.append(_contrast(m))
        i = int(np.argmin(cs))
        centre = _vertex(zs, cs, i)
        trace.append({"span_um": span * 1e6, "best_um": centre * 1e6, "edge": i in (0, n - 1)})
        if i in (0, n - 1) and level == 0:
            continue                                    # minimum at the edge: search again around it, same span
        if level < len(shrink):
            span *= shrink[level]
    f.defocus = centre
    return {"defocus_m": centre, "trace": trace}
