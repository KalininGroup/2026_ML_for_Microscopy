"""Sensitivity of the 220 discrepancy to origin and detector smoothing."""

from study import polar, angular, gaussian_filter
import numpy as np


def probe(real, twin, radius):
    out = {}
    for name, image in [
        ("data", real),
        ("twin", twin),
        ("blurred", gaussian_filter(twin, 4)),
    ]:
        values = []
        for i in (-0.5, 0, 0.5):
            for j in (-0.5, 0, 0.5):
                p = polar(image, (127.5 + i, 127.5 + j))
                for n in (18, 36, 72):
                    for w in (1, 2, 3):
                        for shift in (0, 360 // n):
                            values.append(
                                angular(np.roll(p, shift, axis=0), radius, w, n)
                            )
        out[name] = (min(values), max(values))
    return out
