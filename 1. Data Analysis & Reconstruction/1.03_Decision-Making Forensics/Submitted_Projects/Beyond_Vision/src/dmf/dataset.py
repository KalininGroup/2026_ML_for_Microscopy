"""Choice problems, labels and the DEV / LOCKED protocol.

Candidate sets (label-free) and choices (labels) are loaded by separate functions.
``load_choices`` is the only sanctioned way to obtain labels and enforces:

* LOCKED steps (70-99) are refused until ``configs/final_eval_frozen.json`` is a valid,
  sealed freeze record (decision D-012).
* ``gpt2`` labels are refused until ``reports/frozen/gpt01_content_models.json`` is a
  valid, sealed record of the frozen gpt0/gpt1 content models (decision D-013).

"Valid" is defined in ``dmf.protocol.verify``; the mere existence of a file unlocks
nothing. Every read of a protected label is appended to ``reports/label_access_log.jsonl``.
Candidate loading never touches a selection field (``dmf.io.load_candidates``).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import io, protocol

DEV_STEPS = np.arange(0, 70)
LOCKED_STEPS = np.arange(70, 100)
SET_OF_TRACE = {name: ("B" if name == "gpt2" else "A") for name in io.ALL_TRACES}
SET_REFERENCE = {"A": "gpt0", "B": "gpt2"}

FINAL_FREEZE_FILE = protocol.FINAL_FREEZE_FILE
GPT01_FREEZE_FILE = protocol.GPT01_FREEZE_FILE
LockedDataError = protocol.LockedDataError


@dataclass(frozen=True)
class CandidateSets:
    """One collection of 100 choice problems. Contains no labels."""

    name: str
    patches: np.ndarray    # (100, 20, 20, 20) float64, values in [0, 1]
    positions: np.ndarray  # (100, 20, 2) int, (x, y) patch centres


def _default_data_dir() -> Path:
    return io.project_root() / "data"


@lru_cache(maxsize=None)
def _window_index(data_dir: Path) -> dict:
    img = io.load_patch_image(data_dir)
    windows = np.lib.stride_tricks.sliding_window_view(img, (io.PATCH, io.PATCH))
    index: dict[bytes, list] = {}
    for r in range(windows.shape[0]):
        for c in range(windows.shape[1]):
            index.setdefault(windows[r, c].tobytes(), []).append((c + io.HALF, r + io.HALF))
    return index


def _raw_patches(name: str, data_dir: Path) -> np.ndarray:
    return io.load_candidates(name, data_dir)


@lru_cache(maxsize=None)
def _load_candidate_sets(data_dir: Path) -> dict[str, CandidateSets]:
    index = _window_index(data_dir)
    out = {}
    for set_name, ref in SET_REFERENCE.items():
        raw = _raw_patches(ref, data_dir)
        pos = np.empty(raw.shape[:2] + (2,), dtype=int)
        for t in range(raw.shape[0]):
            for j in range(raw.shape[1]):
                hits = index.get(np.ascontiguousarray(raw[t, j]).tobytes())
                if hits is None or len(hits) != 1:
                    raise ValueError(f"set {set_name} step {t} cand {j}: no unique image match")
                pos[t, j] = hits[0]
        out[set_name] = CandidateSets(set_name, raw.astype(np.float64), pos)
    for name, set_name in SET_OF_TRACE.items():
        if not np.array_equal(_raw_patches(name, data_dir), _raw_patches(SET_REFERENCE[set_name], data_dir)):
            raise ValueError(f"{name} does not carry candidate collection {set_name}")
    return out


def load_candidate_sets(data_dir: Path | None = None) -> dict[str, CandidateSets]:
    """Collections "A" (gpt0, gpt1, simulated0-6) and "B" (gpt2), with coordinates."""
    return _load_candidate_sets(Path(data_dir) if data_dir else _default_data_dir())


def _validated_steps(steps) -> np.ndarray:
    arr = np.asarray(steps)
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise ValueError("steps must be a one-dimensional array of integers")
    if arr.size and (arr.min() < 0 or arr.max() >= io.N_STEPS):
        raise ValueError(f"steps must lie in 0..{io.N_STEPS - 1}; negative indices are not accepted")
    return arr.astype(int)


def load_choices(
    trace: str,
    steps: np.ndarray = DEV_STEPS,
    data_dir: Path | None = None,
    root: Path | None = None,
    purpose: str = "",
) -> np.ndarray:
    """Selected candidate index for the requested steps, subject to the protocol.

    Only the requested steps are read. LOCKED steps and ``gpt2`` need valid freeze
    records; each such read is logged with ``purpose``.
    """
    root = Path(root) if root else io.project_root()
    data_dir = Path(data_dir) if data_dir else _default_data_dir()
    if trace not in io.ALL_TRACES:
        raise ValueError(f"unknown trace {trace!r}; expected one of {io.ALL_TRACES}")
    steps = _validated_steps(steps)
    locked = bool(steps.size and steps.max() >= LOCKED_STEPS[0])
    data_file = io.trace_path(trace, data_dir).name
    try:
        if locked:
            protocol.verify(root, "final", data_dir, data_files=[data_file])
        if trace == "gpt2":
            protocol.verify(root, "gpt01", data_dir, data_files=[data_file])
    except protocol.FreezeError as exc:
        what = f"steps >= {LOCKED_STEPS[0]} are LOCKED" if locked else "gpt2 labels are locked"
        raise LockedDataError(f"{what}: {exc}") from None
    if steps.size and (locked or trace == "gpt2"):
        protocol.log_access(root, {"trace": trace, "n_steps": int(steps.size), "first_step": int(steps.min()),
                                   "last_step": int(steps.max()), "purpose": purpose})
    return io.load_selections(trace, data_dir, steps)


def all_windows(data_dir: Path | None = None) -> np.ndarray:
    """Every 20x20 window of the patch image, shape (237, 237, 20, 20), for preference maps."""
    img = io.load_patch_image(Path(data_dir) if data_dir else _default_data_dir())
    return np.lib.stride_tricks.sliding_window_view(img.astype(np.float64), (io.PATCH, io.PATCH))
