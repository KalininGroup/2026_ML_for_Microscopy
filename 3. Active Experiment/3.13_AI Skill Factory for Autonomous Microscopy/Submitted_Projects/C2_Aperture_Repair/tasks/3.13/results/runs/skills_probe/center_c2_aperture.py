"""Probe skill: C2 aperture centring with the vendor AutoScript auto-function only (no twin.* calls)."""
from autoscript_tem_microscope_client.structures import RunApertureCenteringSettings

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture with AutoFunctions.RunApertureCentering.", "parameters": {}}


def run(m):
    r = m.auto_functions.run_aperture_centering(RunApertureCenteringSettings(aperture_mechanism_type="C2"))
    return {"quality": str(getattr(r, "quality", "")), "message": str(getattr(r, "message", ""))[:200]}
