"""Factory experiment E4: beam diameter / intensity control and the lit area on the Ceta (randomized column)."""
import numpy as np
from twin import *
from autoscript_tem_microscope_client.structures import Point
m = connect()
print("beam_diameter", m.optics.beam_diameter, "intensity", m.optics.intensity)
def stat(tag):
    d, px, dt = grab(m, 512)
    pk = np.percentile(d, 99.5); lit = d > 0.25 * pk
    ys, xs = np.nonzero(lit)
    print("%-22s int %.4f bd %.3g  mean %.0f p99.5 %.0f lit %.2f centroid (%.0f,%.0f) dt %.1f" % (tag, m.optics.intensity, m.optics.beam_diameter, d.mean(), pk, lit.mean(), xs.mean() if len(xs) else -1, ys.mean() if len(xs) else -1, dt), flush=True)
    return d
for bd in (2e-6, 5e-6, 15e-6):
    try:
        m.optics.beam_diameter = bd
    except Exception as e:
        print("bd set failed", e); break
    stat("bd=%g" % bd)
for it in (0.30, 0.60, 0.80):
    m.optics.intensity = it; stat("int=%.2f" % it)
