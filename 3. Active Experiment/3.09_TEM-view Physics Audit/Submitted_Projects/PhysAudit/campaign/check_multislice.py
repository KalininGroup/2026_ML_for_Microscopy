"""Independent propagation control for finding 01. Run from repository root on CPU."""
from contextlib import redirect_stdout
import sys
import json
from pathlib import Path

import numpy as np

from mic3.instrument.abtem_oracle import run_oracle
from mic3.instrument.client import Instrument
from mic3.physics import focal_spread_A, relativistic_chromatic_factor, wavelength_A


def ring(a):
    im = a.image.astype(float)
    w = np.hanning(len(im))
    ft = np.fft.fft2((im - im.mean()) * np.outer(w, w))
    k = np.fft.fftfreq(len(im), a.pixel_A)
    r = np.hypot(k[:, None], k)
    return np.sqrt(np.sum(abs(ft[(r > .44) & (r < .50)]) ** 2))


def check(inst, fov, preset):
    kv = 300
    f = relativistic_chromatic_factor(kv)
    cfg = dict(mode="tem", specimen="gr", fov_nm=fov, kV=kv, defocus_nm=-10, corrector=True)
    images, outputs = [], []
    for current, override in [(0, True), (1e-5, True), (1e-5, False)]:
        voltage = np.sqrt((2e-5)**2 - (2*current/f)**2)
        cfg.update({"profile.Cc": .5, "profile.dE": .05, "profile.dVV": float(voltage),
                    "profile.dII": current})
        # abTEM uses the Gaussian 1/e half-width, not sigma.
        width = np.sqrt(2)*focal_spread_A(.5, .05, kv, voltage, current)
        overrides = {"optics": {"focal_spread_A": width}} if override else {}
        a, req = run_oracle(inst, cfg, preset=preset, overrides=overrides)
        images.append(a)
        outputs.append(req["optics"]["focal_spread_A"])
    ref, matched, exported = images
    g = 2/(np.sqrt(3)*2.46)
    expected = np.exp(-.25*(np.pi*wavelength_A(kv)*g**2)**2*(outputs[2]**2-outputs[0]**2))
    return dict(preset=preset, fov_nm=fov, pixel_A=ref.pixel_A, shape=ref.image.shape,
                spread_1e_A=outputs, matched_ratio=ring(matched)/ring(ref),
                exported_ratio=ring(exported)/ring(ref), narrow_ring_prediction=expected)


if __name__ == "__main__":
    with redirect_stdout(sys.stderr), Instrument() as inst:
        rows = [check(inst, fov, preset) for fov, preset in [(10, "quick"), (14, "quick"), (14, "full")]]
    for row in rows:
        assert abs(row["matched_ratio"] - 1) < .001, row
        assert abs(row["exported_ratio"] - row["narrow_ring_prediction"]) < .005, row
    assert np.ptp([row["exported_ratio"] for row in rows]) < .002
    print(json.dumps(rows, indent=2))
    Path("results/audit/multislice.json").write_text(json.dumps(rows, indent=2)+"\n")
