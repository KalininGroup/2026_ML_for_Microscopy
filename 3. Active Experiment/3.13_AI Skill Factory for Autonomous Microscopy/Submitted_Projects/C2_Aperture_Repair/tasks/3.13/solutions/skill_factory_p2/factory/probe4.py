"""Factory experiment E3: what the camera sees after the eucentric prepare (randomized column)."""
import time, sys, json, math
import numpy as np
from twin import *
from autoscript_tem_microscope_client.structures import StagePosition
m = connect()
out = {}
d, px, dt = grab(m, 512); out["cur"] = d; print("current state img mean %.1f std %.1f px %.2f" % (d.mean(), d.std(), px * 1e9), flush=True)
print("intensity", m.optics.intensity, "beam shift", m.optics.deflectors.beam_shift, "image shift", m.optics.deflectors.image_shift, "mag", m.optics.magnification.value.nominal)
T = truth(m); print({k: T[k] for k in ("beamShift", "c2Aperture", "eucentricZ_um", "defocus_nm", "projector", "gunTilt", "gunShift", "c2Stig")})
mt = mtruth(m)["last"]; print("mtruth", {k: mt.get(k) for k in ("lod", "px_nm", "field_nm", "centre_nm")}, "objects", len(mt.get("objects") or []))
m.specimen.stage.absolute_move(StagePosition(a=math.radians(3)))
d2, px, dt = grab(m, 512); out["tilt3"] = d2
m.specimen.stage.absolute_move(StagePosition(a=0.0))
print("tilted mean %.1f std %.1f diff %.2f" % (d2.mean(), d2.std(), np.abs(d2 - d).mean()))
np.savez_compressed("/private/tmp/claude-501/p2/probe4.npz", **out)
