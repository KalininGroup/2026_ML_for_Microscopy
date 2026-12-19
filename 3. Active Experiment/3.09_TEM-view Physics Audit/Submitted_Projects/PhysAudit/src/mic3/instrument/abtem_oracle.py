"""Converged dynamical-multislice ground truth: ``temview_abtem.simulate(tem.abtem_request(...))``.

The oracle takes TEM-view's own description of the current state (``abtem_request``), optionally overrides
optics/run fields (e.g. to switch the focal-spread convention or raise sampling for a convergence check),
runs abTEM, and returns an :class:`~mic3.instrument.client.Acquisition` so the same black-box observables
apply to both. Results are cached on disk by request hash.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from mic3.instrument.client import Acquisition, Instrument
from mic3.instrument.paths import resolve_vendor_paths

CACHE_DIR = Path("runs/abtem_cache")


def _deep_update(d: dict, u: dict) -> dict:
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            _deep_update(d[k], v)
        else:
            d[k] = v
    return d


def request_hash(req: dict) -> str:
    r = {k: v for k, v in req.items() if k != "created"}
    return hashlib.sha256(json.dumps(r, sort_keys=True, default=str).encode()).hexdigest()[:20]


def simulate_request(req: dict, cache_dir: Path | None = CACHE_DIR) -> Acquisition:
    resolve_vendor_paths().activate()
    import temview_abtem  # noqa: PLC0415

    h = request_hash(req)
    path = (cache_dir / f"{h}.npz") if cache_dir else None
    if path is not None and path.exists():
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["__meta__"]))
        arrays = {k: z[k] for k in z.files if k != "__meta__"}
    else:
        t0 = time.time()
        out = temview_abtem.simulate(req)
        arrays = {k: np.asarray(v) for k, v in out["arrays"].items()}
        meta = dict(out["meta"])
        meta.setdefault("wall_s", time.time() - t0)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            buf = io.BytesIO()
            np.savez_compressed(buf, __meta__=json.dumps(meta, default=str), **arrays)
            path.write_bytes(buf.getvalue())
    return Acquisition(
        arrays=arrays,
        calibration=dict(meta.get("calibration") or {}),
        mode=str(meta.get("mode", req.get("mode", ""))),
        config={"abtem_request_hash": h},
        reported_optics=dict(meta.get("optics") or {}),
        meta=meta,
        source="abtem",
    )


def run_oracle(instrument: Instrument, config: dict[str, Any], preset: str = "quick", seed: int = 0,
               overrides: dict[str, Any] | None = None, cache_dir: Path | None = CACHE_DIR) -> tuple[Acquisition, dict]:
    """Configure TEM-view, export its state as an abTEM request, apply ``overrides`` and simulate."""
    req = copy.deepcopy(instrument.abtem_request(config, preset=preset, seed=seed))
    if overrides:
        _deep_update(req, copy.deepcopy(overrides))
    return simulate_request(req, cache_dir=cache_dir), req
