"""Challenge 3.11 solution: run(microscope, sample, out_dir) for `python -m mlm3.zone_axis za_solution.py`.

Everything is in za_auto.py (next to this file): eucentric height -> isolated particle -> nano-beam zone check and
alignment -> Thon-ring focus -> HRTEM at 660 kx. Calibrations that belong to the instrument (stage and beam-shift
Jacobians) are kept between specimens of one session.
"""
import math
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import za_auto as Z  # noqa: E402


def _safe_finish(m, sample, out_dir):
    """Whatever went wrong: TEM imaging, nominal Scherzer focus, one HRTEM image (the score needs an image)."""
    try:
        from autoscript_tem_microscope_client.enumerations import ProjectorMode
        m.optics.projector_mode = ProjectorMode.IMAGING
        m.detectors.screen.retract()
        c2 = m.optics.aperture_mechanisms.get_mechanism("C2")
        c2.aperture = next(a for a in c2.apertures if a.name == "150")
        m.optics.spot_size_index = 3
        m.optics.intensity = 0.75
        lam = Z.wavelength_nm()
        m.optics.focusing.tem.defocus = -1.2 * math.sqrt(Z.CS_MM * 1e6 * lam) * 1e-9
        return [Z.hrtem(out_dir, sample)]
    except Exception:                                                   # noqa: BLE001
        traceback.print_exc()
        return []


def run(microscope, sample, out_dir):
    Z.init(microscope)
    t0 = time.time()
    try:
        res = Z.run_all(sample, out_dir)
    except Exception as ex:                                              # noqa: BLE001
        traceback.print_exc()
        res = {"images": _safe_finish(microscope, sample, out_dir), "error": repr(ex)}
    res["seconds"] = time.time() - t0
    return res
