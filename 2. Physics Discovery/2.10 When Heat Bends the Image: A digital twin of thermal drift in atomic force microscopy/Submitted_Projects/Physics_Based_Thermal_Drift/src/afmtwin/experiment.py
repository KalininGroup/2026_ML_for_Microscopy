"""Glue: run the synthetic instrument through a programme while scanning continuously."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .registration import frame_mid_times, register_sequence
from .scan import ScanConfig, acquire, make_reference
from .truth import TruthRun, run_truth

SENSOR_KEYS = ["S1_heater_tc", "S2_holder_centre", "S3_holder_edge", "S4_holder_base"]


@dataclass
class Session:
    truth: TruthRun
    cfg: ScanConfig
    ref: np.ndarray
    origin: float
    frames: list
    pixel_times: list
    true_pixel_drift: list
    t_start: np.ndarray
    offsets: np.ndarray     # registered offsets relative to frame 0 (nm)

    @property
    def t_mid(self):
        return frame_mid_times(self.t_start, self.cfg)

    def input_signal(self, name):
        if name == "setpoint":
            return self.truth.programme.setpoint(self.truth.sensors["t"])
        return self.truth.sensors[name]

    def obs_absolute(self, model_frame0=None):
        """Registered offsets turned into absolute drift estimates.
        Scanning starts with the instrument at equilibrium, so frame 0 ~ 0 drift unless
        a model value for frame 0 is provided."""
        base = 0.0 if model_frame0 is None else model_frame0
        return self.offsets + base


def run_session(programme, seed=0, cfg: ScanConfig | None = None, ref_seed=7, keep_frames=True,
                t_first=0.0):
    cfg = cfg or ScanConfig()
    truth = run_truth(programme, seed=seed)
    ref, origin = make_reference(cfg, ref_seed)
    rng = np.random.default_rng(seed + 1000)
    starts = np.arange(t_first, programme.duration - cfg.frame_time, cfg.frame_time)
    frames, ptimes, pdrift = [], [], []
    for t0 in starts:
        z, tp, d = acquire(ref, origin, cfg, truth.drift_at, t0, rng)
        frames.append(z.astype(np.float32)); ptimes.append(tp); pdrift.append(d.astype(np.float32))
    offsets = register_sequence(frames, cfg)
    if not keep_frames:
        frames = []
    return Session(truth, cfg, ref, origin, frames, ptimes, pdrift, starts, offsets)


def build_obs(session: Session, mode: str = "markers"):
    """Calibration observations as per-axis (sparse operator, values) pairs.

    mode='frames'  : classical frame registration for X, Y, Z (frame-averaged, relative to frame 0)
    mode='markers' : time-stamped marker tracking for X, Y; frame registration for Z
    """
    from .markers import interp_operator, track, window_operator

    t = session.truth.sensors["t"]
    Wop = window_operator(t, session.t_start, session.cfg.frame_time)
    from scipy import sparse
    ones = sparse.csr_matrix(np.ones((Wop.shape[0] - 1, 1)))
    Wrel = (Wop[1:] - ones @ Wop[0]).tocsr()  # relative to frame 0
    frame_obs = [(Wrel, session.offsets[1:, k]) for k in range(3)]
    if mode == "frames":
        return frame_obs
    T, T0, DX, DY = track(session.frames, session.t_start, session.cfg, session.offsets)
    Op = (interp_operator(t, T) - interp_operator(t, T0)).tocsr()
    session.markers = (T, T0, DX, DY)
    return [(Op, DX), (Op, DY), frame_obs[2]]
