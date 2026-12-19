"""Stage (b): restore the beam by aligning the source tilt (gtX, gtY) and shift (gsX, gsY).

Read-out used: ``gunTransmission`` (free, and it follows the controls at once, with no instrument
time). Model (PUBLIC-SIM, see ``semhunt.physics``)::

    ln T = -|gt - a|^2 / 0.06 - |gs - b|^2 / 0.10

with the aligned point (a, b) unknown. The difference of ln T between two settings is linear in
(a, b), so four probe settings plus the start reading give four linear equations: the aligned
point follows exactly, and the fifth write sets it. Other controls can ride on each of these
writes (one ``set`` carries up to 64 controls), which is how stage (a) costs no write of its own.

The model is checked, never trusted: after the final write the transmission is read back. If it
is below ``accept``, a model-free search takes over (three-point parabola in ln T per axis), and
it too is bounded by the stage's action allowance.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import physics as ph
from ..instrument import Tracked

AXES = ("gtX", "gtY", "gsX", "gsY")
K = np.array([ph.GUN_K_TILT, ph.GUN_K_TILT, ph.GUN_K_SHIFT, ph.GUN_K_SHIFT])


def solve_aligned(points: np.ndarray, lnT: np.ndarray) -> np.ndarray:
    """Aligned point from >= 5 (setting, ln T) pairs under the public model (least squares)."""
    p0, l0 = points[0], lnT[0]
    A = 2.0 * (points[1:] - p0) / K
    rhs = (lnT[1:] - l0) + ((points[1:] ** 2 - p0 ** 2) / K).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return sol


def predicted_lnT(point: np.ndarray, aligned: np.ndarray) -> float:
    return float(-(((point - aligned) ** 2) / K).sum())


def _read_T(t: Tracked) -> float:
    return float(t.readouts()["gunTransmission"])


def _current(t: Tracked) -> np.ndarray:
    return np.array([float(t.controls[k]) for k in AXES])


def probe_plan(p0: np.ndarray, delta: float = 0.12) -> list[np.ndarray]:
    """Four probe settings: one axis moved at a time, toward the middle of the control range."""
    out = []
    for i in range(4):
        p = p0.copy()
        p[i] += -delta if p0[i] > 0 else delta
        out.append(p)
    return out


def align_source(t: Tracked, first_extra: dict[str, Any] | None = None, last_extra: dict[str, Any] | None = None,
                 delta: float = 0.12, accept: float = 0.97) -> dict:
    """Align the source. Needs ``t.controls`` to hold the current gt/gs values (call ``t.state()`` first).

    Args:
        first_extra: other controls to send with the first probe write (stage (a) rides here).
        last_extra: other controls to send with the final write.

    Returns:
        dict: ``T_start``, ``T_end``, ``aligned`` (the four control values), ``writes``, ``method``.
    """
    tr = t.trace
    a0 = t.usage.actions
    p0 = _current(t)
    T0 = float(t.ro.get("gunTransmission", float("nan")))
    if not np.isfinite(T0):
        T0 = _read_T(t)
    pts, lnT = [p0], [math.log(max(T0, 1e-300))]
    tr.decision("beam", "start reading", T=T0, setting=dict(zip(AXES, p0.tolist())))
    extra = dict(first_extra or {})
    for i, p in enumerate(probe_plan(p0, delta)):
        r = t.set(why=f"source probe {i + 1}/4" + (" + geometry and imaging set-up" if extra else ""),
                  **dict(zip(AXES, p.tolist())), **extra)
        extra = {}
        applied = np.array([float(r.get("applied", {}).get(k, v)) for k, v in zip(AXES, p)])
        T = _read_T(t)
        pts.append(applied)
        lnT.append(math.log(max(T, 1e-300)))
    P, L = np.array(pts), np.array(lnT)
    sol = np.clip(solve_aligned(P, L), -1.0, 1.0)
    resid = float(np.abs([predicted_lnT(p, sol) - l for p, l in zip(P, L)]).max())
    tr.decision("beam", "model solve", aligned=dict(zip(AXES, sol.tolist())), max_lnT_residual=resid)
    t.set(why="source aligned (model)", **dict(zip(AXES, sol.tolist())), **(last_extra or {}))
    T_end = _read_T(t)
    method = "model"
    if not (T_end >= accept):
        tr.decision("beam", "model result below the acceptance level: model-free search", T=T_end, accept=accept)
        T_end = _parabola_search(t, accept)
        method = "model+search"
    out = {"T_start": T0, "T_end": T_end, "aligned": {k: float(t.controls[k]) for k in AXES},
           "writes": t.usage.actions - a0, "method": method}
    tr.decision("beam", "source aligned", **out)
    return out


def _parabola_search(t: Tracked, accept: float, step: float = 0.15, rounds: int = 2) -> float:
    """Model-free: per axis, read ln T at -step, 0, +step and jump to the vertex of the parabola."""
    T = _read_T(t)
    for rnd in range(rounds):
        for k in AXES:
            if T >= accept or t.stage_actions_left() < 3:
                return T
            x0 = float(t.controls[k])
            ys = [math.log(max(T, 1e-300))]
            xs = [x0]
            for dx in (-step, step):
                x = float(np.clip(x0 + dx, -1, 1))
                t.set(why=f"source search {k}", **{k: x})
                xs.append(x)
                ys.append(math.log(max(_read_T(t), 1e-300)))
            c2, c1, _ = np.polyfit(xs, ys, 2)
            best = float(np.clip(-c1 / (2 * c2), -1, 1)) if c2 < 0 else xs[int(np.argmax(ys))]
            t.set(why=f"source search {k}: vertex", **{k: best})
            T = _read_T(t)
        step *= 0.5
    return T
