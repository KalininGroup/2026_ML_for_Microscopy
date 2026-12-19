"""Read-only access to the raw challenge files.

Only trusted, hash-verified official files are ever opened. Pickles go through an
allow-list unpickler: the allow-list, not the static opcode scan in
``scripts/audit_data.py``, is what prevents arbitrary code from being imported.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

PATCH = 20
HALF = PATCH // 2
N_CAND = 20
N_STEPS = 100
PATCH_CHANNEL = 2  # Amplitude2, verified in docs/DATA_AUDIT.md section 4
CHANNELS = ("Height", "Amplitude1", "Amplitude2", "Phase1", "Phase2", "Frequency")

GPT_TRACES = ("gpt0", "gpt1", "gpt2")
SIM_TRACES = tuple(f"simulated{i}" for i in range(7))
ALL_TRACES = GPT_TRACES + SIM_TRACES

_ALLOWED_GLOBALS = {
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}
_STEP_FIELDS = {"patches", "selected_candidate", "selected_patch", "position"}


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that refuses every global except numpy array reconstruction."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def trace_path(name: str, data_dir: Path) -> Path:
    kind = "gpt" if name.startswith("gpt") else "simulated"
    return Path(data_dir) / f"{kind}_decision_trace_{name[len(kind):]}.pkl"


def _load_raw(name: str, data_dir: Path) -> dict:
    """Unpickle one trace and check its step keys and field names. Reads no field value.

    Unpickling necessarily materialises every record, labels included, in memory. The
    separation below is therefore a *logical* protocol protection: it controls which
    values project code looks at. It is not cryptographic isolation of the labels.
    """
    if name not in ALL_TRACES:
        raise ValueError(f"unknown trace {name!r}; expected one of {ALL_TRACES}")
    with open(trace_path(name, data_dir), "rb") as fh:
        raw = RestrictedUnpickler(fh).load()
    if sorted(raw) != list(range(N_STEPS)):
        raise ValueError(f"{name}: step keys are not exactly 0..{N_STEPS - 1}")
    for t in range(N_STEPS):
        if not _STEP_FIELDS <= set(raw[t]):
            raise ValueError(f"{name} step {t}: missing fields {_STEP_FIELDS - set(raw[t])}")
    return raw


def load_candidates(name: str, data_dir: Path) -> np.ndarray:
    """Candidate patches of all steps, (100, 20, 20, 20), ascending step order. Label-free.

    Only the ``patches`` field is read and validated; no selection field is accessed.
    """
    raw = _load_raw(name, data_dir)
    out = np.empty((N_STEPS, N_CAND, PATCH, PATCH), dtype=np.asarray(raw[0]["patches"]).dtype)
    for t in range(N_STEPS):  # explicit order, not dict iteration order
        patches = np.asarray(raw[t]["patches"])
        if patches.shape != (N_CAND, PATCH, PATCH) or not np.isfinite(patches).all():
            raise ValueError(f"{name} step {t}: bad candidate array {patches.shape}")
        out[t] = patches
    return out


def load_selections(name: str, data_dir: Path, steps) -> np.ndarray:
    """``selected_candidate`` for exactly the given steps, validated for those steps only.

    THE LABELS. Analysis code must not call this directly; ``dmf.dataset.load_choices``
    enforces the DEV / LOCKED protocol and is the only caller.
    """
    raw = _load_raw(name, data_dir)
    out = np.array([int(raw[int(t)]["selected_candidate"]) for t in steps], dtype=int)
    if out.size and not ((out >= 0) & (out < N_CAND)).all():
        raise ValueError(f"{name}: selection out of range in the requested steps")
    return out


def load_stack(data_dir: Path) -> np.ndarray:
    """All six AFM channels as (6, 256, 256), in the wave's native orientation."""
    from igor2 import binarywave

    wave = binarywave.load(str(Path(data_dir) / "scan_main_0000.ibw"))["wave"]
    return np.moveaxis(np.array(wave["wData"]), -1, 0)


def load_patch_image(data_dir: Path) -> np.ndarray:
    """The image the patches were cut from: min-max normalised Amplitude2, transposed."""
    chan = load_stack(data_dir)[PATCH_CHANNEL].T
    return ((chan - chan.min()) / (chan.max() - chan.min())).astype(np.float32)


def verify_inventory(data_dir: Path, summary_json: Path) -> dict[str, bool]:
    """Compare raw files with the SHA-256 values recorded by the data audit."""
    recorded = json.loads(Path(summary_json).read_text())["inventory"]
    return {
        name: hashlib.sha256((Path(data_dir) / name).read_bytes()).hexdigest() == meta["sha256"]
        for name, meta in recorded.items()
    }
