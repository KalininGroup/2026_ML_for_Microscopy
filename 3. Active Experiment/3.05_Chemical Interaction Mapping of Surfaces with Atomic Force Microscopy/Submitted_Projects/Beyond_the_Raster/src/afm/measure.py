"""The only observation interface passed to a policy."""
from contextlib import contextmanager
from dataclasses import dataclass

import h5py
import numpy as np
from scipy.interpolate import PchipInterpolator

from .setup import simulator


@dataclass(frozen=True, slots=True)
class Reading:
    x: float
    y: float
    z: float
    dwell: float
    seconds: float
    index: int
    current: float
    drive: float
    phase: float


class Meter:
    __slots__ = ("__sim", "__curves", "__rng", "__m", "__scale", "__floor",
                 "__sigma", "__tref", "__started", "__history")

    def __init__(self, sim, curves, protocol, scenario, seed):
        self.__sim = sim
        self.__curves = curves
        self.__rng = np.random.default_rng(seed)
        self.__m = scenario["m"]
        self.__scale = scenario["dwell_scaled"]
        self.__floor = protocol["minimum_dwell_s"]
        self.__sigma = protocol["noise"]["sigma_phase_rad"]
        self.__tref = protocol["noise"]["t_ref_s"]
        self.__started = False
        self.__history = []

    def reset(self, x, y, z):
        if self.__started:
            raise RuntimeError("Already initialised")
        self.__sim.reset(x, y, z)
        self.__started = True

    @property
    def history(self):
        return tuple(self.__history)

    def measure(self, x, y, z, dwell):
        return self.__read(dwell, (x, y, z))

    def hold(self, dwell):
        return self.__read(dwell, None)

    def __read(self, dt, xyz):
        if not self.__started:
            raise RuntimeError("No initialisation")
        if not np.isfinite(dt) or dt < self.__floor:
            raise ValueError("Dwell below floor or nonfinite")
        r = self.__sim.hold(dt) if xyz is None else self.__sim.measure(*xyz, dt)
        z = r.command_z_a
        sigma = [float(p(np.clip(z, p.x[0], p.x[-1]))) for p in self.__curves]
        sigma.append(self.__sigma)
        eps = self.__m * self.__rng.standard_normal(3) * sigma
        if self.__scale:
            eps *= np.sqrt(self.__tref/dt)
        obs = Reading(r.command_x_a, r.command_y_a, z, dt, r.time_s, r.measurement_index,
                      float(r.current_na + eps[0]), float(r.frequency_shift_hz + eps[1]),
                      float(r.phase_error_rad + eps[2]))
        self.__history.append(obs)
        return obs


@contextmanager
def session(path, protocol, scenario, seed, *, instrument_options=None):
    """Optional plant settings affect TipVoxel only; the policy never sees them."""
    with h5py.File(path, "r") as f, simulator()(path, drift_velocity_a_per_s=tuple(
            scenario["drift_A_s"]), **(instrument_options or {})) as sim:
        # Hold dataset handles for HDF5's chunk cache only; no signal data read.
        handles = [f[key] for key in ("Current", "FrequencyShift")]
        curves = []
        for d in handles:
            g = f["Noise" + d.name]
            curves.append(PchipInterpolator(g["zMeasured"][:], g["sigmaMeasured"][:]))
        meter = Meter(sim, curves, protocol, scenario, seed)
        meter.reset(*protocol["start_A"])
        yield meter
        log = meter.history
        if len(log) != sim.measurement_count or not np.isclose(
                sum(r.dwell for r in log), sim.elapsed_time_s):
            raise RuntimeError("Command accounting mismatch")
