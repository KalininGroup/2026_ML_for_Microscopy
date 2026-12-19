"""Public level definition and scale factors in the units specified for L2."""
import math
from .core.protocol import L, D
NOMINAL = {}
EXPECTED = ({(lens, key) for lens in L[2:] for key in ("z_mm", "gain", "half_width_mm")} |
            {(coil, key) for coil in D[1:] for key in ("z_mm", "gain_mT_per_unit", "rotation_deg")})
LABELS = {f"{name}.{key}" for name, key in EXPECTED}


def prior_sigma(key, nominal):
    if key == "half_width_mm":
        return 0.15 * nominal[key]
    if key == "gain_mT_per_unit":
        return 0.10 * nominal[key]
    return {"z_mm": 2.0, "gain": 0.05, "rotation_deg": 5., "hysteresis": .002}[key]


def configure(names, design):
    if NOMINAL and NOMINAL != design:
        raise ValueError("A fresh interpreter is required after a public design change")
    if not isinstance(names, dict) or set(names) != {n for n, k in EXPECTED}:
        raise ValueError("Incorrect L2 element set")
    rows = [(n, k) for n, keys in names.items() for k in keys]
    if len(rows) != 33 or set(rows) != EXPECTED:
        raise ValueError("Incorrect L2 parameter set")
    for n in (*L, *D, "c2_aperture"):
        keys = (("z_mm", "half_width_mm", "peak_field_T_at_1", "gain") if n in L else
                ("z_mm", "gain_mT_per_unit", "rotation_deg") if n in D else ("z_mm", "diameter_um"))
        if not all(math.isfinite(design[n][key]) for key in keys):
            raise ValueError("Incomplete nominal calibration")
    NOMINAL.update(design)


def peak_mib():
    try:
        import resource, sys
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1048576 if sys.platform == "darwin" else 1024)
    except ImportError:
        return 0.0
