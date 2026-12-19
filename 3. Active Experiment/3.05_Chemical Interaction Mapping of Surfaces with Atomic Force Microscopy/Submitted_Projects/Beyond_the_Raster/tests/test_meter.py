from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from afm.measure import Meter


class Fake:
    def reset(self, *xyz):
        self.xyz = xyz
        self.time = self.count = 0
        return "forbidden"

    def measure(self, x, y, z, dt):
        self.xyz = x, y, z
        self.time += dt
        self.count += 1
        return SimpleNamespace(command_x_a=x, command_y_a=y, command_z_a=z,
                               time_s=self.time, measurement_index=self.count, current_na=1,
                               frequency_shift_hz=2, phase_error_rad=0, resonance_readout_hz=28522)

    def hold(self, dt):
        return self.measure(*self.xyz, dt)


def make(m=1, scaled=False):
    curve = PchipInterpolator([0, 1], [1, 2])
    return Meter(Fake(), [curve, curve],
                 dict(minimum_dwell_s=0.01, noise=dict(sigma_phase_rad=0.002, t_ref_s=0.04)),
                 dict(m=m, dwell_scaled=scaled), 10)


def test_rules():
    meter = make()
    with pytest.raises(RuntimeError):
        meter.hold(0.1)
    assert meter.reset(0, 0, 0) is None
    with pytest.raises(RuntimeError):
        meter.reset(0, 0, 0)
    for dt in [0.009, np.inf, np.nan, -1]:
        with pytest.raises(ValueError):
            meter.measure(0, 0, 0, dt)
        with pytest.raises(ValueError):
            meter.hold(dt)
    assert not meter.history
    r = meter.measure(2, 1, 3, 0.01)
    assert not hasattr(r, "resonance_readout_hz") and not hasattr(meter, "get_diagnostics")
    assert r.drive != 2 and r.phase != 0 and r.current != 1
    h = meter.hold(0.01)
    assert h.drive != r.drive and h.x == 2 and h.seconds == 0.02
    assert h.index == 2 and meter.history == (r, h)


def test_seed_and_bandwidth():
    def read(m, scaled):
        meter = make(m, scaled)
        meter.reset(0, 0, 1)
        return meter.hold(0.01).drive
    assert read(0, False) == 2
    assert read(1, False) == read(1, False)
    assert read(1, True) - 2 == pytest.approx(2*(read(1, False)-2))
