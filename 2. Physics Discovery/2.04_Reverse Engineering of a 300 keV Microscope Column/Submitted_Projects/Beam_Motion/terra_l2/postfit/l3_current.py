"""X3I condenser settings and current observations over the budgeted client."""
import numpy as np
KEYS = [("c1_lens", "z_mm"), ("c1_lens", "half_width_mm"), ("c1_lens", "gain"), ("c1_lens", "hysteresis"),
        ("c2_lens", "z_mm"), ("c2_lens", "half_width_mm"), ("c2_lens", "gain"), ("c2_lens", "hysteresis"),
        ("c2_aperture", "z_mm"),
        ("c3_lens", "z_mm"), ("c3_lens", "half_width_mm"), ("c3_lens", "gain"), ("c3_lens", "hysteresis")]
LENSES = ("c1_lens", "c2_lens", "c3_lens")       # the C3 field tail reaches the C2-aperture plane: it enters Omega too
EXPOSURE, BINNING = 1e-6, 16                                # the current is all we need: cheapest image


def design(n=6):
    """Tuples (c1, c2, c3, d1, d2, d3): excitations and approach direction (+1 from below, -1 from above)."""
    lv = np.linspace(0.5, 1.5, n)
    out = []
    for a in lv:
        for b in lv:
            out.append((float(a), float(b), 1.0, 1, 1, 1))
    for c in (0.5, 0.75, 1.25, 1.5):
        for a, b in [(1.0, 1.0), (0.7, 1.3), (1.3, 0.7)]:
            out.append((a, b, c, 1, 1, 1))
    for a, b, c in [(1.0, 1.0, 1.0), (0.8, 1.2, 0.8), (1.2, 0.8, 1.2), (0.7, 0.7, 1.3), (1.3, 1.3, 0.7)]:
        for d in [(-1, 1, 1), (1, -1, 1), (1, 1, -1), (-1, -1, -1)]:        # hysteresis: same point, other side
            out.append((a, b, c) + d)
    return out


def set_with_direction(dev, name, v, d):
    """Approach v from below (d=+1) or above (d=-1) so that the lens' last change has sign d."""
    dev.set_lens(name, max(v - 0.05, 0.0) if d > 0 else min(v + 0.05, 2.0))
    dev.set_lens(name, v)


def acquire_currents(dev, des):
    cur = []
    for st in des:
        dev.reset()
        for n, v, d in zip(LENSES, st[:3], st[3:]):
            set_with_direction(dev, n, v, d)
        shot = dev.acquire(exposure_s=EXPOSURE, binning=BINNING)
        cur.append(float(shot["beam_current_A"]))
    return np.array(cur)
