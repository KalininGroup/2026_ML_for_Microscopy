"""Learned settings predictor for the tuning tool: proposes Ki, line rate, Kp and setpoint from ONE scan, without trial scans.

    from copilot.quality.tune_net import TuneNet, features
    net = TuneNet.load(path)                                   # weights outside the repo until the supervisor says otherwise
    proposal = net.propose(scan, settings, pixel_size_nm=px, f0_hz=..., zeta=...)

Input (what an operator has after one scan): the recorded trace / retrace heights and error channels of a scan at `settings`, the
pixel size, and the scanner's Z resonance f0_hz and damping zeta (instrument constants, measured once per scanner; they give the
stability limit Ki < 2 zeta 2 pi f0 of `afm_sim.LoopParams`). Features: `metrics.analyse` and `quality_score` numbers, band spectra
of height, error and trace-minus-retrace, the settings in log scale and their distance to the stability limit.
Output, relative to the scan's settings: log2 of the line-rate factor, log2(Ki / stability limit), Kp, log2 of the setpoint factor.
Trained on labels of `tune_settings.optimise` (the search, unchanged) in simulation: goal = the same image error as the input scan.

Self-check: `conda run -n microhack python -m copilot.quality.tune_net`.
"""
from __future__ import annotations

import math
import sys

import numpy as np

__all__ = ["FEATURES", "features", "stability_limit", "TuneNet", "OUTPUTS"]

_BANDS = 10
_EDGE = 8
OUTPUTS = ("d_rate", "ki_over_limit", "Kp", "d_setpoint")


def stability_limit(f0_hz: float, zeta: float) -> float:
    return 2.0 * zeta * 2.0 * math.pi * f0_hz


def _bands(img: np.ndarray) -> np.ndarray:
    """log10 of the mean power spectrum along the fast axis, in _BANDS log-spaced bands of cycles per pixel."""
    a = np.asarray(img, dtype=float)[:, _EDGE:-_EDGE]
    a = a - a.mean(axis=1, keepdims=True)
    p = np.mean(np.abs(np.fft.rfft(a * np.hanning(a.shape[1]), axis=1)) ** 2, axis=0)[1:]
    k = np.arange(1, len(p) + 1) / a.shape[1]
    edges = np.logspace(np.log10(k[0]), np.log10(0.5) + 1e-9, _BANDS + 1)
    out = [p[(k >= lo) & (k < hi)].mean() if np.any((k >= lo) & (k < hi)) else np.nan for lo, hi in zip(edges[:-1], edges[1:])]
    return np.log10(np.asarray(out) + 1e-12)


_SCALARS = ("err_est_nolines_nm", "noise_rms_nm", "tracking_rms_nm", "signal_rms_nm", "lambda_nm", "tracking_h_rms_nm", "signal_h_rms_nm",
            "lambda_h_nm", "line_common_rms_nm", "within_error_nm", "noise_nm", "tracking_nm")
FEATURES = (tuple(f"log_{k}" for k in _SCALARS) + ("lag_px", "raw_ratio")
            + tuple(f"{c}_band{i}" for c in ("height", "error", "diff") for i in range(_BANDS))
            + ("log2_Ki", "log2_rate", "Kp", "log2_setpoint", "log2_px", "log2_f0", "log2_zeta", "log2_Ki_over_limit", "log2_rate_x_px"))


def features(scan: dict, settings: dict, *, pixel_size_nm: float, f0_hz: float, zeta: float) -> np.ndarray:
    """One feature row (np.float32, len(FEATURES)); NaN where a number cannot be computed (the model replaces it)."""
    from copilot.quality.metrics import analyse
    from copilot.quality.score import quality_score

    ht, hr, et, er = (np.asarray(scan[k], dtype=float) for k in ("height_trace", "height_retrace", "error_trace", "error_retrace"))
    m = analyse(ht, hr, et, er, pixel_size_nm=pixel_size_nm)
    q = quality_score(ht, hr, et, er, pixel_size_nm=pixel_size_nm)
    both = {**m, **{k: q[k] for k in ("within_error_nm", "noise_nm", "tracking_nm")}}
    lg = [math.log10(both[k]) if both[k] is not None and np.isfinite(both[k]) and both[k] > 0 else np.nan for k in _SCALARS]
    lim = stability_limit(f0_hz, zeta)
    row = lg + [m["lag_px"], m["raw_ratio"]] + list(_bands(ht)) + list(_bands(et)) + list(_bands(ht - hr)) + [
        math.log2(settings["Ki"]), math.log2(settings["line_rate_hz"]), settings["Kp"], math.log2(settings["setpoint_nm"]),
        math.log2(pixel_size_nm), math.log2(f0_hz), math.log2(zeta), math.log2(settings["Ki"] / lim),
        math.log2(settings["line_rate_hz"] * pixel_size_nm)]
    return np.asarray(row, dtype=np.float32)


def targets(start: dict, best: dict, f0_hz: float, zeta: float) -> np.ndarray:
    return np.asarray([math.log2(best["line_rate_hz"] / start["line_rate_hz"]), math.log2(best["Ki"] / stability_limit(f0_hz, zeta)),
                       best["Kp"], math.log2(best["setpoint_nm"] / start["setpoint_nm"])], dtype=np.float32)


def to_settings(y, start: dict, f0_hz: float, zeta: float, params: dict | None = None) -> dict:
    from copilot.quality.tune_settings import PARAMS
    params = PARAMS if params is None else params
    s = {"line_rate_hz": start["line_rate_hz"] * 2.0 ** float(y[0]), "Ki": stability_limit(f0_hz, zeta) * 2.0 ** float(y[1]),
         "Kp": float(y[2]), "setpoint_nm": start["setpoint_nm"] * 2.0 ** float(y[3])}
    return {k: float(min(max(v, params[k].low), params[k].high)) if k in params else float(v) for k, v in s.items()}


class TuneNet:
    """Ensemble of small MLPs (torch, CPU) on standardised features; NaN features -> 0 after standardising, plus a NaN flag each."""

    def __init__(self, n_in: int = len(FEATURES), hidden: int = 128, members: int = 5, seed: int = 0):
        import torch
        torch.manual_seed(seed)
        self.mu = np.zeros(n_in, np.float32)
        self.sd = np.ones(n_in, np.float32)
        self.ymu = np.zeros(len(OUTPUTS), np.float32)
        self.ysd = np.ones(len(OUTPUTS), np.float32)
        self.nets = [self._mlp(2 * n_in, hidden) for _ in range(members)]

    @staticmethod
    def _mlp(n_in, hidden):
        import torch.nn as nn
        return nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1),
                             nn.Linear(hidden, len(OUTPUTS)))

    def _x(self, X):
        import torch
        X = np.asarray(X, np.float32)
        nan = np.isnan(X)
        z = np.where(nan, 0.0, (X - self.mu) / self.sd)
        return torch.tensor(np.concatenate([np.clip(z, -6, 6), nan.astype(np.float32)], axis=1))

    def fit(self, X, Y, *, epochs: int = 300, lr: float = 2e-3, wd: float = 1e-3, log=print):
        import torch
        X, Y = np.asarray(X, np.float32), np.asarray(Y, np.float32)
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
        self.mu, self.sd = np.nan_to_num(self.mu), np.nan_to_num(self.sd, nan=1.0)
        self.ymu, self.ysd = Y.mean(0), Y.std(0) + 1e-6
        x, y = self._x(X), torch.tensor((Y - self.ymu) / self.ysd)
        n = len(x)
        for j, net in enumerate(self.nets):
            g = torch.Generator().manual_seed(j)
            opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            for ep in range(epochs):
                net.train()
                perm = torch.randperm(n, generator=g)
                for i in range(0, n, 128):
                    b = perm[i:i + 128]
                    loss = torch.nn.functional.smooth_l1_loss(net(x[b]), y[b])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()
            log(f"member {j}: train loss {loss.item():.3f}")
        return self

    def predict(self, X) -> np.ndarray:
        import torch
        x = self._x(np.atleast_2d(X))
        with torch.no_grad():
            out = np.mean([n.eval()(x).numpy() for n in self.nets], axis=0)
        return out * self.ysd + self.ymu

    def propose(self, scan: dict, settings: dict, *, pixel_size_nm: float, f0_hz: float, zeta: float, params: dict | None = None) -> dict:
        y = self.predict(features(scan, settings, pixel_size_nm=pixel_size_nm, f0_hz=f0_hz, zeta=zeta))[0]
        return to_settings(y, settings, f0_hz, zeta, params)

    def save(self, path) -> None:
        import torch
        stats = {k: torch.as_tensor(np.asarray(getattr(self, k), np.float32)) for k in ("mu", "sd", "ymu", "ysd")}
        torch.save({**stats, "hidden": int(self.nets[0][0].out_features), "nets": [n.state_dict() for n in self.nets]}, path)

    @classmethod
    def load(cls, path) -> "TuneNet":
        import torch
        d = torch.load(path, map_location="cpu", weights_only=True)       # plain tensors only: a crafted file cannot run code
        t = cls(len(d["mu"]), d["hidden"], len(d["nets"]))
        t.mu, t.sd, t.ymu, t.ysd = (d[k].numpy() for k in ("mu", "sd", "ymu", "ysd"))
        for n, s in zip(t.nets, d["nets"]):
            n.load_state_dict(s)
        return t


def _self_check() -> int:
    import dataclasses
    import tempfile
    from pathlib import Path
    from copilot.quality import tune_settings as ts
    from copilot.sim.dilate import dilate_tips
    g = ts.sample("spikes", 1, n=128)
    ideal = dilate_tips(g["surface"], g["tip"], g["pixel_size_nm"])
    st = {"Ki": 4000.0, "line_rate_hz": 3.0, "Kp": 0.0, "setpoint_nm": 5.0}
    s = ts.simulated_scan(ideal, st, pixel_size_nm=1.0, loop=dataclasses.replace(g["loop"], f0_hz=10e3, zeta=0.1), scan_seed=0)
    f = features(s, st, pixel_size_nm=1.0, f0_hz=10e3, zeta=0.1)
    assert f.shape == (len(FEATURES),) and np.isfinite(f[-9:]).all(), f
    y = targets(st, dict(st, Ki=8000.0, line_rate_hz=6.0), 10e3, 0.1)
    back = to_settings(y, st, 10e3, 0.1)
    assert abs(back["Ki"] - 8000) < 1e-3 and abs(back["line_rate_hz"] - 6) < 1e-6, back
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, len(FEATURES))).astype(np.float32)
    X[::7, 3] = np.nan
    Y = np.stack([X[:, 0], X[:, 1] * 0.5, np.zeros(300), X[:, 2] > 0], 1).astype(np.float32)
    net = TuneNet(members=2).fit(X, Y, epochs=60, log=lambda *_: None)
    err = np.abs(net.predict(X) - Y)[:, :2].mean()
    assert err < 0.25, err
    with tempfile.TemporaryDirectory() as d:
        net.save(Path(d) / "n.pt")
        assert np.allclose(TuneNet.load(Path(d) / "n.pt").predict(X[:5]), net.predict(X[:5]), atol=1e-5)
    p = net.propose(s, st, pixel_size_nm=1.0, f0_hz=10e3, zeta=0.1)
    assert set(p) == set(st) and all(ts.PARAMS[k].low <= p[k] <= ts.PARAMS[k].high for k in p), p
    print(f"features {len(FEATURES)}, toy fit error {err:.3f}, proposal {p}")
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(_self_check())
