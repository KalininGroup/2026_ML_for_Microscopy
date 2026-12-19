"""Generate deterministic algebraic inputs, never an instrument ID or a camera call."""
from __future__ import annotations
import math


def reference():
    import common
    return {
        element: {
            key: (.0025 if key == "hysteresis" else float(common.NOM[element][key]))
            for key in keys
        }
        for element, keys in common.PUBLIC.items()
    }


def manufacture():
    import numpy as np
    import acquire3
    import gfit
    import paired
    import sourcefit

    # The frozen routines expect summaries in mm, amperes and electrons. No pixels
    # are generated. A positive occupancy merely denotes an available summary.
    rows = []
    for control in acquire3.schedule():
        meta = dict(pixel_size_m=56e-6, binning=4, exposure_s=130e-6,
                    beam_current_A=1e-9, electrons=1e-9 * 130e-6 / 1.602176634e-19)
        rows.append(dict(control=control, meta=meta, pixels=64, intensity=meta['electrons'],
                         x=0., y=0., r=0.))
    if len(rows) != 102:
        raise ValueError("The L3 schedule has changed.")

    def set_flux(record, nanoamperes):
        m = record['meta']
        m['beam_current_A'] = float(nanoamperes) * 1e-9
        m['electrons'] = m['beam_current_A'] * m['exposure_s'] / 1.602176634e-19
        record['intensity'] = m['electrons']

    target = reference()
    q = sourcefit.vector(target)
    source = sourcefit.Inputs(rows)
    source.h = .125
    currents, radii = source.predict(q)
    selected = sourcefit.select(rows)
    if len(selected) != 38 or selected[0] is not rows[28]:
        raise ValueError("The calibrated anchor or source schedule has changed.")
    for record, log_i, r in zip(selected, currents, radii):
        set_flux(record, math.exp(log_i))
        record['r'] = float(r)

    # For an unshifted nominal gun the physical kernel supplies ideal off-axis
    # centroids and current ratios. The RMS is a declared test constant.
    gun = [r for r in rows if r['control']['d'] == -1 and r['control']['a']]
    controls = np.asarray([[r['control'][k] for k in ('c1', 'c2', 'a')] for r in gun])
    gun_i, centroids, _ = gfit.predict(q, np.zeros(3), controls)
    for record, flux, z in zip(gun, gun_i, centroids):
        set_flux(record, flux)
        record.update(x=float(z.real), y=float(z.imag), r=.50)

    # Ideal direct-beam moments and ideal diffraction vectors. Use the same radius
    # convention as paired.values(), including its existing multiplicative factor.
    x = np.asarray([target[e][k] for e, k in paired.KEYS])
    pupil = paired.pupil([], q)
    count = 0
    for record in rows:
        c = record['control']
        if c['kind'] == 'source' or c['i'] == 0:
            continue
        descriptor = np.array([c[k] for k in ('i', 'b', 'd', 'a', 'sign', 'br')] + [0.]*3)
        a, b, r = paired.ray(x, descriptor, pupil, True)
        if c['br']:
            record['det'] = {'x': float(a), 'y': float(b)}
        else:
            record.update(x=float(a), y=float(b), r=float(r)*1.0011723041906193)
        count += 1
    if count != 60 or len(gun) != 4:
        raise ValueError("Invalid view partition.")
    return rows
