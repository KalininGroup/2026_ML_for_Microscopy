"""Closed-loop corrector tuning: acquire, estimate the residual aberrations, correct, repeat.

Works on the restricted microscope only (``set``, ``aberrations``, ``acquire``, ``state``), so
the same logic can go into a submission. The estimator is any callable that maps a stack of
Ronchigrams to the 10 residual values (``Aberrations.as_array`` order, knob units).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tem_align.aberrations import FOLD, Aberrations, phase_error, to_vector

Estimator = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class LoopConfig:
    offsets_nm: tuple[float, ...] = (0.0, -20.0, 20.0, -60.0, 60.0)  # as in the training data
    budget: int = 150
    max_rounds: int = 30
    gain: float = 1.0  # fraction of the estimated residual that is corrected each round
    stop_error: float = 0.3  # stop when the estimated phase error (pi/4 units) is below this
    wavelength_pm: float = 2.5079
    cone_mrad: float = 30.0


@dataclass
class LoopTrace:
    """What happened, for diagnostics. ``estimated_error`` is the estimator's own opinion."""

    acquisitions: int = 0
    estimated_error: list[float] = field(default_factory=list)
    knobs: list[np.ndarray] = field(default_factory=list)
    stopped: str = ""


def read_knobs(tem: Any) -> Aberrations:
    """Current knob settings of the restricted microscope, including the Cs knob reading."""
    state = tem.state()
    ab = state["aberrations"]
    vec = {k: tuple(to_vector(ab[k], ab[k + "a"], n)) for k, n in FOLD.items()}
    cs_knob = float(tem.aberrations().get("Cs_knob_um", 0.0))
    return Aberrations(float(state["defocus_nm"]), cs_knob, vec["A1"], vec["B2"], vec["A2"], vec["A3"])


def set_knobs(tem: Any, knobs: Aberrations) -> None:
    defocus, kwargs = knobs.knobs()
    tem.set(defocus_nm=defocus)
    tem.aberrations(**kwargs)


def acquire_stack(tem: Any, offsets_nm: tuple[float, ...]) -> np.ndarray:
    """Ronchigrams at the defocus offsets around the current setting; the setting is restored."""
    base = float(tem.state()["defocus_nm"])
    frames = []
    for offset in offsets_nm:
        if offset:
            tem.set(defocus_nm=base + offset)
        frames.append(np.asarray(tem.acquire().image, dtype=np.float32))
    tem.set(defocus_nm=base)
    return np.stack(frames)


def tune(tem: Any, estimator: Estimator, cfg: LoopConfig | None = None) -> LoopTrace:
    """Tune the corrector and leave the knobs at the setting the estimator judged best.

    Each round costs ``len(offsets_nm)`` acquisitions. The setting with the lowest estimated
    phase error seen so far is kept: a bad estimate late in the run cannot undo earlier
    progress, as long as the estimator can tell good from bad.
    """
    cfg = cfg or LoopConfig()
    trace = LoopTrace()
    per_round = len(cfg.offsets_nm)
    best_error, best_knobs = np.inf, read_knobs(tem)
    for _ in range(cfg.max_rounds):
        if trace.acquisitions + per_round > cfg.budget:
            trace.stopped = "budget"
            break
        knobs = read_knobs(tem)
        residual = np.asarray(estimator(acquire_stack(tem, cfg.offsets_nm)), dtype=float)
        trace.acquisitions += per_round
        error = phase_error(Aberrations.from_array(residual), cfg.wavelength_pm, cfg.cone_mrad)
        trace.estimated_error.append(error)
        trace.knobs.append(knobs.as_array())
        if error < best_error:
            best_error, best_knobs = error, knobs
        if error < cfg.stop_error:
            trace.stopped = "converged"
            break
        set_knobs(tem, Aberrations.from_array(knobs.as_array() - cfg.gain * residual))
    else:
        trace.stopped = "max_rounds"
    set_knobs(tem, best_knobs)
    return trace


def checkpoint_offsets(checkpoint: str) -> tuple[float, ...] | None:
    """The defocus offsets a checkpoint was trained on, if it records them (needs torch)."""
    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return tuple(saved["offsets_nm"]) if saved.get("offsets_nm") else None


def torch_estimator(checkpoint: str, device: str = "cpu") -> Estimator:
    """An estimator from a ``temalign train`` checkpoint (needs torch)."""
    import torch

    from tem_align.model import RonchNet

    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model = RonchNet(frames=saved["frames"], width=saved["width"], size=saved["size"],
                     input_bin=saved.get("input_bin", 1)).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()

    def estimate(stack: np.ndarray) -> np.ndarray:
        frames = torch.from_numpy(np.ascontiguousarray(stack, dtype=np.float32))[None].to(device)
        return model.predict(frames)[0].cpu().numpy()

    return estimate
