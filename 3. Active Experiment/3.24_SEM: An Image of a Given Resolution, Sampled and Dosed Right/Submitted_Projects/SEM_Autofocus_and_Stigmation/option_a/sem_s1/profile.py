"""Instrument profiles and task specifications.

The controller reads every tool-specific number from an instrument profile
(sem_s1/config/<tool>.yaml) and every task-specific number from a task file
(sem_s1/config/tasks_s1.yaml). To run on another microscope, copy a profile,
then fill it with `python -m sem_s1.calibrate`.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "config"
DEFAULT_INSTRUMENT = CONFIG_DIR / "gemini500_twin.yaml"
DEFAULT_TASKS = CONFIG_DIR / "tasks_s1.yaml"

_REQUIRED = ("aperture_index", "probe_current_A", "optics_source", "stig_matrix_um_per_pct",
             "reference_width_m", "scan_dwell_s", "scan_line_overhead_s", "focus_store",
             "focus_width_px", "focus_scan_rate", "max_wd_move_m", "max_stig_step_pct")


def _resolve(path) -> Path:
    p = Path(path)
    if not p.is_file() and (CONFIG_DIR / p).is_file():
        p = CONFIG_DIR / p
    return p


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) and v else v
    return out


class Instrument(dict):
    """An instrument profile: a dict of the YAML keys, with a few derived helpers."""

    @property
    def stig_matrix(self) -> np.ndarray:
        return np.asarray(self["stig_matrix_um_per_pct"], float)

    @property
    def dwell(self) -> list[float]:
        return [float(d) for d in self["scan_dwell_s"]]

    def frame_time(self, rate: int, width: int, height: int) -> float:
        """Seconds to scan one frame at a scan rate (dwell per pixel plus line flyback)."""
        return height * (width * self.dwell[rate] + float(self["scan_line_overhead_s"][rate]))

    def current_limits(self, kv: float) -> tuple[float, float]:
        """(min, max) probe current in A at a high tension. `max` (and `min`) may be a number
        or a {kV: value} table; a table is read at the nearest listed kV."""
        def at(v):
            if isinstance(v, dict):
                tab = {float(k): float(x) for k, x in v.items()}
                return tab[min(tab, key=lambda k: abs(k - kv))]
            return float(v)
        lim = self["probe_current_A"]
        return at(lim["min"]), at(lim["max"])

    def alpha_table(self, kv: float) -> float:
        tab = {float(k): float(v) for k, v in self["alpha_rad"].items()}
        ks = sorted(tab)
        return float(np.interp(kv, ks, [tab[k] for k in ks]))

    def alpha_at_current(self, kv: float, current_a: float) -> float:
        """alpha (rad) from the alpha_vs_current table {kV: [[current A, alpha rad], ...]}: linear in
        log(current) at the nearest calibrated kV, held constant outside the calibrated range."""
        tab = {float(k): v for k, v in self["alpha_vs_current"].items()}
        rows = sorted(tab[min(tab, key=lambda k: abs(k - kv))])
        return float(np.interp(np.log(current_a), [np.log(r[0]) for r in rows], [r[1] for r in rows]))

    def focus_shift_table(self, kv: float, current_a: float) -> float:
        """Best-focus WD shift (m) at a probe current, relative to the profile's reference current."""
        tab = {float(k): v for k, v in (self.get("focus_shift_m") or {}).items()}
        if not tab:
            return 0.0
        k = min(tab, key=lambda x: abs(x - kv))
        pts = sorted((float(i), float(z)) for i, z in tab[k])
        return float(np.interp(current_a, [p[0] for p in pts], [p[1] for p in pts]))


def load_instrument(path=DEFAULT_INSTRUMENT) -> Instrument:
    p = _resolve(path)
    data = yaml.safe_load(p.read_text()) or {}
    if "extends" in data:
        base = load_instrument(p.parent / data.pop("extends"))
        data = _merge(dict(base), data)
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise ValueError("%s: missing %s" % (p, ", ".join(missing)))
    if data["optics_source"] not in ("readback", "table"):
        raise ValueError("%s: optics_source must be readback or table" % p)
    return Instrument(data)


def load_tasks(path=DEFAULT_TASKS) -> dict[str, dict]:
    """Task name -> settings, with `defaults` merged into every task."""
    data = yaml.safe_load(_resolve(path).read_text())
    defaults = data.pop("defaults", {})
    return {name: _merge(defaults, spec) for name, spec in data.items()}
