"""Execute a pre-registered sweep against the instrument (or the abTEM oracle) and judge it.

Sampling controls are applied automatically from each measurement's ``k_feature``: points probing beyond
``max_k_over_nyquist`` x Nyquist (default 0.8) or below ``min_k_times_fov`` cycles per FOV (default 3) are
excluded with a reason instead of being counted as discrepancies.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from mic3.audit.hypothesis import GateError, Hypothesis, Registry
from mic3.audit.measures import MEASURES, compute
from mic3.instrument.client import Acquisition, Instrument

DEFAULT_MAX_K_OVER_NYQUIST = 0.8
DEFAULT_MIN_K_TIMES_FOV = 3.0
RAW_DIR = Path("runs/audit_raw")


@dataclass
class PointResult:
    index: int
    config: dict[str, Any]
    predicted: float
    measured: float | None = None
    uncertainty: float | None = None
    residual: float | None = None
    rel_residual: float | None = None
    z: float | None = None
    passed: bool | None = None
    excluded: str | None = None
    k_feature: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    acquisition: dict[str, Any] = field(default_factory=dict)


@dataclass
class SweepResult:
    hypothesis_id: str
    hypothesis_hash: str
    sweep_id: str
    source: str
    started_at: str
    finished_at: str
    observable: str
    unit: str
    tolerance: dict[str, Any]
    verdict: str  # consistent | discrepant | inconclusive
    n_valid: int
    n_pass: int
    points: list[PointResult]
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sampling_exclusion(h: Hypothesis, k: float | None, extras: dict[str, Any]) -> str | None:
    if k is None or not math.isfinite(k):
        return None
    max_frac = next((c.max_k_over_nyquist for c in h.controls if c.kind == "nyquist" and c.max_k_over_nyquist),
                    DEFAULT_MAX_K_OVER_NYQUIST)
    min_cyc = next((c.min_k_times_fov for c in h.controls if c.kind == "fov" and c.min_k_times_fov),
                   DEFAULT_MIN_K_TIMES_FOV)
    kn, kf = extras.get("k_nyquist"), extras.get("k_fov")
    if kn and k > max_frac * kn:
        return f"nyquist: k_feature={k:.4g} 1/Å > {max_frac} x k_Nyquist={kn:.4g} 1/Å"
    if kf and k < min_cyc * kf:
        return f"fov: k_feature={k:.4g} 1/Å < {min_cyc} cycles/FOV ({min_cyc * kf:.4g} 1/Å)"
    return None


def judge(h: Hypothesis, p: PointResult) -> None:
    if not p.excluded and p.measured is not None and math.isinf(p.measured):
        # an infinite observable (e.g. zero noise variance between exposures) is a measured failure, not a glitch
        p.residual, p.rel_residual, p.passed = math.inf, math.inf, False
        return
    if p.excluded or p.measured is None or not math.isfinite(p.measured):
        p.passed = None
        if not p.excluded:
            p.excluded = "measurement failed (no finite value)"
        return
    p.residual = p.measured - p.predicted
    p.rel_residual = p.residual / p.predicted if p.predicted else None
    if p.uncertainty:
        p.z = p.residual / p.uncertainty
    t = h.tolerance
    if t.kind == "rel":
        p.passed = abs(p.rel_residual if p.rel_residual is not None else math.inf) <= t.value
    elif t.kind == "abs":
        p.passed = abs(p.residual) <= t.value
    else:
        p.passed = p.z is not None and abs(p.z) <= t.value


def verdict(h: Hypothesis, points: list[PointResult]) -> tuple[str, int, int]:
    valid = [p for p in points if p.passed is not None]
    n_pass = sum(bool(p.passed) for p in valid)
    if not valid:
        return "inconclusive", 0, 0
    if h.tolerance.combine == "all":
        ok = n_pass == len(valid)
    else:
        ok = n_pass / len(valid) >= float(h.tolerance.combine.split(":")[1])
    return ("consistent" if ok else "discrepant"), len(valid), n_pass


class SweepRunner:
    def __init__(self, instrument: Instrument | None, registry: Registry, raw_dir: Path | None = RAW_DIR):
        self.instrument = instrument
        self.registry = registry
        self.raw_dir = raw_dir

    def _acquire_pair(self, h: Hypothesis, cfg: dict, acquire_fn) -> tuple[Acquisition, Acquisition | None]:
        m = MEASURES[h.sweep.observable]
        ref = None
        if m.needs_reference:
            ref = acquire_fn(h.sweep.reference_config(cfg))
        acq = acquire_fn(cfg)
        if m.needs_second_exposure:
            self.instrument.step(1)
            ref = self.instrument.acquire(None, steps=h.sweep.steps)
        return acq, ref

    def run(self, hypothesis_id: str, acquire_fn=None, source: str = "temview",
            point_indices: list[int] | None = None) -> SweepResult:
        h = self.registry.require(hypothesis_id)  # <- the gate
        if acquire_fn is None:
            if self.instrument is None:
                raise GateError("no instrument connected")
            acquire_fn = lambda cfg: self.instrument.acquire(cfg, steps=h.sweep.steps)  # noqa: E731
        started = datetime.now(timezone.utc).isoformat()
        sweep_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + f"-{source}"
        pts = h.sweep.points()
        raw: dict[str, np.ndarray] = {}
        results: list[PointResult] = []
        for i, (cfg, pred) in enumerate(zip(pts, h.predictions)):
            if point_indices is not None and i not in point_indices:
                continue
            pr = PointResult(index=i, config=cfg, predicted=pred)
            try:
                acq, ref = self._acquire_pair(h, cfg, acquire_fn)
                res = compute(h.sweep.observable, acq, ref, h.resolved_args(cfg))
                pr.measured, pr.uncertainty, pr.k_feature = res.value, res.uncertainty, res.k_feature
                pr.extras = {k: v for k, v in res.extras.items() if not isinstance(v, list) or len(v) <= 400}
                pr.acquisition = acq.summary()
                pr.excluded = _sampling_exclusion(h, res.k_feature, res.extras)
                main = acq.image
                raw[f"p{i}_main"] = main if main.size <= 600_000 else main[::2, ::2]
                if ref is not None:
                    raw[f"p{i}_ref"] = ref.image if ref.image.size <= 600_000 else ref.image[::2, ::2]
            except Exception as e:  # noqa: BLE001
                pr.excluded = f"error: {type(e).__name__}: {e}"
            judge(h, pr)
            results.append(pr)
        v, n_valid, n_pass = verdict(h, results)
        valid = [p for p in results if p.passed is not None]
        summary = {}
        if valid:
            rr = np.array([p.rel_residual for p in valid if p.rel_residual is not None], float)
            summary = {"max_abs_residual": float(max(abs(p.residual) for p in valid)),
                       "median_rel_residual": float(np.median(rr)) if rr.size else None,
                       "max_abs_rel_residual": float(np.max(np.abs(rr))) if rr.size else None}
        out = SweepResult(h.id, h.content_hash, sweep_id, source, started, datetime.now(timezone.utc).isoformat(),
                          h.sweep.observable, h.observable_unit, asdict(h.tolerance), v, n_valid, n_pass, results,
                          summary)
        self._save(out, raw)
        return out

    def _save(self, res: SweepResult, raw: dict[str, np.ndarray]) -> Path:
        d = self.registry.root / "sweeps" / res.hypothesis_id
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{res.sweep_id}.json"
        path.write_text(json.dumps(_finite_json(res.to_dict()), indent=2, default=_json_default, allow_nan=False) + "\n", encoding="utf-8")
        if self.raw_dir is not None and raw:
            rd = self.raw_dir / res.hypothesis_id
            rd.mkdir(parents=True, exist_ok=True)
            buf = io.BytesIO()
            np.savez_compressed(buf, **raw)
            (rd / f"{res.sweep_id}.npz").write_bytes(buf.getvalue())
        return path


def _finite_json(value):
    """Preserve exclusions while making failed fits readable by strict JSON parsers."""
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def load_sweep(registry: Registry, hypothesis_id: str, sweep_id: str | None = None, source: str | None = None) -> dict:
    d = registry.root / "sweeps" / hypothesis_id
    files = sorted(d.glob("*.json")) if d.exists() else []
    if source:
        files = [f for f in files if f.stem.endswith(f"-{source}")]
    if sweep_id:
        files = [f for f in files if f.stem == sweep_id]
    if not files:
        raise FileNotFoundError(f"no sweep for {hypothesis_id} (sweep_id={sweep_id}, source={source})")
    return json.loads(files[-1].read_text(encoding="utf-8"))
