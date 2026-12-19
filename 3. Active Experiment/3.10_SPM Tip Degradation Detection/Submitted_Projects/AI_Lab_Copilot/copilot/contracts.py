"""Shared interfaces of the scan co-pilot (work package P0.1). Contract version 1.

Everything that crosses a package border is defined here: the line record, the tip description and its
tip-to-shape function, tracker / event / quality records, the simulator step, and the log file format.
Owned by track B; changes go through a merge session (other tracks build on this file).
Needs numpy only. End-to-end test: `conda run -n microhack python -m copilot.e2e` from the repo root.

Conventions (same as the Auburn emulator and `copilot.tip.villarrubia`)
- Lengths in nm, times in s. Arrays are indexed [row y = slow axis, column x = fast axis].
- Trace and retrace rows are both stored by position (column 0 = x 0 in both).
- A tip is a kernel T[ky, kx] <= 0 with odd sides and the apex at the centre, T = 0 there. T[i, j] is the
  tip height at offset u = (j - kx // 2) * pixel (fast axis), v = (i - ky // 2) * pixel (slow axis).
  Imaging is grey dilation, I(x, y) = max_{u, v} [S(x - u, y - v) + T(u, v)]: a sharp spike is imaged as
  the kernel itself, so a lobe at (+du, +dv) draws a ghost at (+du, +dv) from each feature.
- Line index `line` counts from 0 in acquisition order.
- Tip-change classes are Auburn's five, in its order (`CLASSES`); class 0 is "clean".

Log file: UTF-8 JSON Lines, strict JSON (no NaN / Infinity; a missing number is null). One record per
line, `{"type": <name>, ...fields}`. The first record is a `header`, the last an `end` (absent while the
scan runs or after a crash). Arrays are `{"__nd__": "<f4", "shape": [...], "b64": "..."}` (little-endian
raw bytes, C order, base64). Writers append whole lines and flush; readers ignore an unfinished last line.
Record types: header, action, line, tracker, tip_map, event, quality, command, message, end (`RECORD_TYPES`).
Added within version 1: tip_map (2026-12-16, agreed with tracks A and T); older readers get it as a plain dict.
Writer and follower: `copilot.log`.

Credit: `_depth`, `_reach`, `render_tip`, `tip_reach_nm` and `tip_half_width_px` come from `simulator/tips.py` of the
starter package of challenge 3.10, SPM tip degradation detection, Microscopy Hackathon 3 (Mohtadin Hashemi, Auburn
University). They are not covered by the licence of this repository.
"""
from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = ["CONTRACT_VERSION", "CLASSES", "STRIPE_STATES", "Lobe", "TipParams", "NOMINAL_TIP", "render_tip",
           "tip_reach_nm", "tip_half_width_px", "ScanHeader", "Action", "LineRecord", "TipEvent",
           "TrackerRecord", "TipMap", "QualityRecord", "Command", "Message", "ScanEnd", "RECORD_TYPES", "World",
           "Estimator", "to_json", "from_json", "dumps", "loads"]

CONTRACT_VERSION = 1
CLASSES = ("clean", "gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup")
STRIPE_STATES = ("informative", "flat", "invalid")      # flat = nothing to see; invalid = nonsense data
_PROFILES = ("cone", "paraboloid")
_LOBE_KINDS = ("paraboloid", "apex")


# ----------------------------------------------------------------------------------------------------------
# tip description
# ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Lobe:
    """One extra contact of the tip, top at kernel offset (du, dv) and `recess_nm` >= 0 below the main apex.

    kind "paraboloid": elliptic paraboloid with curvature radius `radius_a_nm` along the axis rotated
        `angle_deg` from +u toward +v and `radius_b_nm` across it (debris).
    kind "apex": a second tip of the main apex's profile and half-angle with cap radius `radius_a_nm`
        (double tip); `radius_b_nm` and `angle_deg` are ignored.
    """
    du_nm: float
    dv_nm: float
    recess_nm: float
    radius_a_nm: float
    radius_b_nm: float | None = None
    angle_deg: float = 0.0
    kind: str = "paraboloid"

    def __post_init__(self):
        rb = self.radius_a_nm if self.radius_b_nm is None else self.radius_b_nm
        for name, val in (("du_nm", self.du_nm), ("dv_nm", self.dv_nm), ("recess_nm", self.recess_nm),
                          ("radius_a_nm", self.radius_a_nm), ("radius_b_nm", rb), ("angle_deg", self.angle_deg)):
            object.__setattr__(self, name, float(val))
        vals = (self.du_nm, self.dv_nm, self.recess_nm, self.radius_a_nm, self.radius_b_nm, self.angle_deg)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("lobe parameters must be finite")
        if self.recess_nm < 0 or min(self.radius_a_nm, self.radius_b_nm) <= 0:
            raise ValueError("lobe needs recess_nm >= 0 and positive radii")
        if self.kind not in _LOBE_KINDS:
            raise ValueError(f"lobe kind must be one of {_LOBE_KINDS}")


@dataclass(frozen=True)
class TipParams:
    """Tip shape as a maximum of lobes: one main apex plus any number of extra contacts.

    Main apex, profile "cone": cone of half-angle `half_angle_deg` (from the tip axis) with a tangent
    spherical cap of radius `radius_nm`; "paraboloid": r^2 / (2 radius_nm). `plateau_radius_nm` > 0 cuts
    the apex off flat at that radius. The default is the nominal probe (2 nm, 15 deg).
    """
    radius_nm: float = 2.0
    half_angle_deg: float = 15.0
    plateau_radius_nm: float = 0.0
    profile: str = "cone"
    lobes: tuple = ()

    def __post_init__(self):
        for name in ("radius_nm", "half_angle_deg", "plateau_radius_nm"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "lobes", tuple(self.lobes))
        if not (0 < self.radius_nm < math.inf):
            raise ValueError("radius_nm must be positive and finite")
        if not 0 < self.half_angle_deg < 90:
            raise ValueError("half_angle_deg must lie strictly between 0 and 90")
        if not (0 <= self.plateau_radius_nm < math.inf):
            raise ValueError("plateau_radius_nm must be >= 0 and finite")
        if self.profile not in _PROFILES:
            raise ValueError(f"profile must be one of {_PROFILES}")
        if not all(isinstance(lobe, Lobe) for lobe in self.lobes):
            raise TypeError("lobes must be Lobe instances")

    @property
    def effective_radius_nm(self) -> float:
        """max(cap radius, plateau radius): the radius the official 3.10 metric compares."""
        return max(self.radius_nm, self.plateau_radius_nm)

    @classmethod
    def from_auburn(cls, state) -> "TipParams":
        """Exact translation of an Auburn `TipState` (read by attribute; the emulator is not imported).
        Its `z_offset_nm` is a per-line baseline shift, not part of the tip, and is dropped."""
        lobes = []
        if state.second_apex:
            du, dv, dz, radius = state.second_apex
            lobes.append(Lobe(du, dv, dz, radius, kind="apex"))
        debris = ((state.debris,) if state.debris is not None else ()) + tuple(state.debris_cluster)
        lobes.extend(Lobe(*lobe, kind="paraboloid") for lobe in debris)
        return cls(state.radius_nm, state.half_angle_deg, state.plateau_radius_nm, state.profile, tuple(lobes))


NOMINAL_TIP = TipParams()


def _depth(r, radius, half_angle_deg, profile):
    """Height of an apex's surface above its top at lateral distance r."""
    if profile == "paraboloid":
        return r * r / (2 * radius)
    angle = np.radians(half_angle_deg)
    tangent = radius * np.cos(angle)                      # cap and cone meet here with equal slope
    cap = radius - np.sqrt(radius ** 2 - np.minimum(r, tangent) ** 2)
    return cap + np.maximum(r - tangent, 0) / np.tan(angle)


def _reach(depth, radius, half_angle_deg, profile):
    """Lateral distance at which an apex's surface is `depth` above its top (inverse of `_depth`)."""
    if profile == "paraboloid":
        return math.sqrt(2 * radius * depth)
    angle = math.radians(half_angle_deg)
    cap = radius * (1 - math.sin(angle))
    if depth <= cap:
        return math.sqrt(depth * (2 * radius - depth))
    return radius * math.cos(angle) + (depth - cap) * math.tan(angle)


def render_tip(tip: TipParams, pixel_size_nm: float, half_width_px, *, dtype=np.float64) -> np.ndarray:
    """Tip-to-shape function: the kernel T[ky, kx] <= 0 (nm) of `tip`, point-sampled at the pixel pitch.

    half_width_px: int h for a (2h+1)^2 kernel, or (hy, hx). The apex sits at the centre with T = 0.
    For a tip made by `TipParams.from_auburn` the float32 result equals Auburn's `tip_kernel` bit for bit
    (same geometry, same order of float64 operations; checked in `copilot.e2e` when the emulator is there).
    """
    if not (pixel_size_nm > 0 and math.isfinite(pixel_size_nm)):
        raise ValueError("pixel_size_nm must be positive and finite")
    hy, hx = (half_width_px, half_width_px) if np.isscalar(half_width_px) else half_width_px
    hy, hx = int(hy), int(hx)
    if hy < 0 or hx < 0:
        raise ValueError("half_width_px must be >= 0")
    u = np.arange(-hx, hx + 1) * float(pixel_size_nm)
    v = (np.arange(-hy, hy + 1) * float(pixel_size_nm))[:, None]
    t = tip
    plateau = _depth(t.plateau_radius_nm, t.radius_nm, t.half_angle_deg, t.profile)
    kernel = 0.0 - np.maximum(_depth(np.hypot(u, v), t.radius_nm, t.half_angle_deg, t.profile) - plateau, 0)
    for lobe in t.lobes:
        du, dv = lobe.du_nm, lobe.dv_nm
        if lobe.kind == "apex":
            shape = _depth(np.hypot(u - du, v - dv), lobe.radius_a_nm, t.half_angle_deg, t.profile)
        else:
            cos, sin = np.cos(np.radians(lobe.angle_deg)), np.sin(np.radians(lobe.angle_deg))
            along = (u - du) * cos + (v - dv) * sin
            across = (v - dv) * cos - (u - du) * sin
            shape = along ** 2 / (2 * lobe.radius_a_nm) + across ** 2 / (2 * lobe.radius_b_nm)
        kernel = np.maximum(kernel, -lobe.recess_nm - shape)
    return kernel.astype(dtype)


def tip_reach_nm(tip: TipParams, relief_nm: float) -> float:
    """A distance beyond which T <= -relief_nm everywhere: tip points that low cannot touch a surface with
    peak-to-valley height `relief_nm`, so a kernel reaching this far images like the full tip."""
    if not (relief_nm > 0 and math.isfinite(relief_nm)):
        raise ValueError("relief_nm must be positive and finite")
    t = tip
    plateau = float(_depth(t.plateau_radius_nm, t.radius_nm, t.half_angle_deg, t.profile))
    reach = _reach(relief_nm + plateau, t.radius_nm, t.half_angle_deg, t.profile)
    for lobe in t.lobes:
        if relief_nm <= lobe.recess_nm:
            continue
        left = relief_nm - lobe.recess_nm
        if lobe.kind == "apex":
            own = _reach(left, lobe.radius_a_nm, t.half_angle_deg, t.profile)
        else:
            own = math.sqrt(2 * max(lobe.radius_a_nm, lobe.radius_b_nm) * left)
        reach = max(reach, math.hypot(lobe.du_nm, lobe.dv_nm) + own)
    return float(reach)


def tip_half_width_px(tips, pixel_size_nm: float, relief_nm: float) -> int:
    """One kernel half-width (px) that is enough for every tip in `tips` on a surface of that relief."""
    tips = (tips,) if isinstance(tips, TipParams) else tuple(tips)
    return int(math.ceil(max(tip_reach_nm(t, relief_nm) for t in set(tips)) / pixel_size_nm))


# ----------------------------------------------------------------------------------------------------------
# records
# ----------------------------------------------------------------------------------------------------------
def _row(a, name: str, n: int | None = None):
    if a is None:
        return None
    a = np.asarray(a)
    if a.ndim != 1 or (n is not None and a.size != n):
        raise ValueError(f"{name} must be 1D" + ("" if n is None else f" with {n} pixels"))
    return a


@dataclass(frozen=True)
class ScanHeader:
    """What is known before the first line. `source`: "afm_sim", "auburn_official", "nanosurf", ...
    `nominal_tip`: the probe as delivered (what an estimator may assume before it has seen data).
    `meta`: free JSON-able details (sample class, loop and noise parameters, file name)."""
    scan_id: str
    n_lines: int
    n_px: int
    pixel_size_nm: float
    line_rate_hz: float | None = None
    source: str = ""
    scan_seed: int | None = None
    meta: dict = field(default_factory=dict)
    nominal_tip: TipParams = NOMINAL_TIP
    contract_version: int = CONTRACT_VERSION

    @classmethod
    def official(cls, scan_info: dict) -> "ScanHeader":
        """Header from the official 3.10 `scan_info` (scan_id, pixel_size_nm, fov_nm, nominal_R0_nm,
        nominal_alpha_deg, n_lines, n_columns, scan_angle_deg). `sample_source` and `sample_category` exist
        on train/val only and are dropped, so no estimator can depend on them."""
        tip = TipParams(radius_nm=scan_info.get("nominal_R0_nm", NOMINAL_TIP.radius_nm),
                        half_angle_deg=scan_info.get("nominal_alpha_deg", NOMINAL_TIP.half_angle_deg))
        meta = {k: scan_info[k] for k in ("fov_nm", "scan_angle_deg") if k in scan_info}
        return cls(scan_id=str(scan_info["scan_id"]), n_lines=int(scan_info["n_lines"]),
                   n_px=int(scan_info["n_columns"]), pixel_size_nm=float(scan_info["pixel_size_nm"]),
                   source="auburn_official", meta=meta, nominal_tip=tip)


@dataclass(frozen=True, eq=False)
class Action:
    """Control input for one line, given to `World.step` before the line is scanned. None = keep.

    line_rate_hz: trace/retrace pairs per second from this line on.
    speed: relative tip speed per pixel, shape (n,) for both directions or (2, n) = (trace, retrace), by
        position; the line time stays fixed (slow here means faster elsewhere). Applies to this line only.
    gains: loop fields to change from this line on, e.g. {"Ki": 3000.0, "setpoint_nm": 4.0}.
    """
    line: int
    line_rate_hz: float | None = None
    speed: np.ndarray | None = None
    gains: dict | None = None

    def __post_init__(self):
        if self.speed is not None:
            s = np.asarray(self.speed, dtype=np.float64)
            if s.ndim not in (1, 2) or (s.ndim == 2 and s.shape[0] != 2):
                raise ValueError("speed must have shape (n,) or (2, n)")
            object.__setattr__(self, "speed", s)


@dataclass(frozen=True, eq=False)
class LineRecord:
    """One scan line as the instrument records it. Heights and errors in nm, all rows by position.

    error_*: feedback error channel (measured deflection minus setpoint); None where the source has none
        (official Auburn streams). t_start_s / line_duration_s: instrument clock, None if unknown.
    diag: free JSON-able per-line scalars from the source (afm_sim: out_of_contact_frac, saturated_frac,
        peak_deflection_nm, mean_speed_nm_s, setpoint_nm). Estimators used for official 3.10 scoring must
        read nothing but `line`, `height_trace`, `height_retrace` and `pixel_size_nm`.
    """
    line: int
    pixel_size_nm: float
    height_trace: np.ndarray
    height_retrace: np.ndarray
    error_trace: np.ndarray | None = None
    error_retrace: np.ndarray | None = None
    t_start_s: float | None = None
    line_duration_s: float | None = None
    diag: dict = field(default_factory=dict)

    def __post_init__(self):
        ht = _row(self.height_trace, "height_trace")
        object.__setattr__(self, "height_trace", ht)
        for name in ("height_retrace", "error_trace", "error_retrace"):
            object.__setattr__(self, name, _row(getattr(self, name), name, ht.size))
        if self.height_retrace is None:
            raise ValueError("height_retrace is required")

    @property
    def n_px(self) -> int:
        return int(self.height_trace.size)

    @classmethod
    def official(cls, y: int, row_trace, row_retrace, pixel_size_nm: float) -> "LineRecord":
        """The record an official 3.10 detector sees: `step(y, row_trace, row_retrace)` and nothing else.
        The rows are kept as given (no copy, no cast: the harness hands read-only float32 arrays)."""
        return cls(int(y), float(pixel_size_nm), row_trace, row_retrace)


@dataclass(frozen=True)
class TipEvent:
    """Signal 1, "the tip changed". `line`: where it was raised (causal). `onset_line`: estimated first
    changed line (<= line), None if unknown. `kind`: one of CLASSES[1:] or "unknown"."""
    line: int
    onset_line: int | None = None
    kind: str = "unknown"
    confidence: float | None = None
    tip_before: TipParams | None = None
    tip_after: TipParams | None = None
    source: str = ""

    def __post_init__(self):
        if self.kind not in CLASSES[1:] + ("unknown",):
            raise ValueError(f"event kind must be one of {CLASSES[1:]} or 'unknown'")


@dataclass(frozen=True)
class TrackerRecord:
    """What an estimator knows after a line. `p_event` and `class_probs` are the official 3.10 answer
    `(p_deg, class_probs)`: causal, class_probs in the order of CLASSES. Validated like the official
    harness: 0 <= p_event <= 1, five finite class_probs >= 0 with |sum - 1| <= 1e-6. `tip`: current tip
    estimate (None: no estimate yet). `segment`: number of events so far. `events`: events raised at this
    line."""
    line: int
    p_event: float
    class_probs: tuple = (1.0, 0.0, 0.0, 0.0, 0.0)
    stripe_state: str = "informative"
    tip: TipParams | None = None
    tip_confidence: float | None = None
    segment: int = 0
    events: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "p_event", float(self.p_event))
        object.__setattr__(self, "class_probs", tuple(float(p) for p in self.class_probs))
        object.__setattr__(self, "events", tuple(self.events))
        if not 0.0 <= self.p_event <= 1.0:                # also rejects NaN
            raise ValueError("p_event must lie in [0, 1]")
        cp = self.class_probs
        if len(cp) != len(CLASSES) or not all(math.isfinite(p) and p >= 0 for p in cp) or abs(sum(cp) - 1) > 1e-6:
            raise ValueError(f"class_probs needs {len(CLASSES)} finite values >= 0 that sum to 1 (tolerance 1e-6)")
        if self.stripe_state not in STRIPE_STATES:
            raise ValueError(f"stripe_state must be one of {STRIPE_STATES}")


@dataclass(frozen=True, eq=False)
class TipMap:
    """A tip estimate as a height map (track T's network), written only on lines with a new estimate.

    line, first_line: newest and oldest scan line used. The map is the tip at `line`. With first_line < event line
        <= line it rests on few lines since the change: mark it so, do not skip it.
    kernel: float32 (nm), in the convention of `render_tip` at `pixel_size_nm`: odd sides, 0 at the centre, <= 0
        elsewhere, an extra apex at (+du, +dv) sits at [hy + dv / px, hx + du / px]. Finite everywhere (no -inf or NaN).
    valid_depth_nm: the map means something only down to this depth below the apex (track T: the height range of its
        input window, which can be too large on nearly flat scenes). Before an erosion, set deeper
        pixels to a very low value (`eroding_kernel`): a deeper tip only loosens the reconstructed surface, so parts
        that were never estimated cannot sharpen it. Compare tip shapes down to this depth only.
    radius_nm: the official radius, max of cap and plateau; radius_is_fallback: a fixed value, not read from the map.
    class_probs: in the order of CLASSES. error_nm: the estimator's own estimate of the map's mean error;
        good for ranking maps only, far too small after blunting or fracture (track T), so never an error bar."""
    line: int
    first_line: int
    pixel_size_nm: float
    kernel: np.ndarray
    valid_depth_nm: float
    radius_nm: float | None = None
    radius_is_fallback: bool = False
    class_probs: tuple | None = None
    error_nm: float | None = None
    source: str = ""

    def __post_init__(self):
        k = np.array(self.kernel, dtype=np.float32)
        object.__setattr__(self, "kernel", k)
        if k.ndim != 2 or not (k.shape[0] % 2 and k.shape[1] % 2):
            raise ValueError("kernel must be 2D with odd sides")
        if not np.isfinite(k).all() or k.max() > 0 or k[k.shape[0] // 2, k.shape[1] // 2] != 0:
            raise ValueError("kernel must be finite, <= 0 and 0 at the centre")
        if not 0 <= self.first_line <= self.line:
            raise ValueError("first_line must lie between 0 and line")
        for name in ("pixel_size_nm", "valid_depth_nm", "radius_nm"):
            v = getattr(self, name)
            if not (v is None and name == "radius_nm") and not (v is not None and math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be positive and finite")
        if self.class_probs is not None:
            object.__setattr__(self, "class_probs", tuple(float(p) for p in self.class_probs))
            if len(self.class_probs) != len(CLASSES):
                raise ValueError(f"class_probs needs {len(CLASSES)} values")

    def eroding_kernel(self, low_nm: float = -1000.0) -> np.ndarray:
        """float64 kernel for `copilot.tip.villarrubia.erode`, with everything below valid_depth_nm at `low_nm`."""
        k = self.kernel.astype(np.float64)
        return np.where(k < -self.valid_depth_nm, low_nm, k)


@dataclass(frozen=True)
class QualityRecord:
    """Signal 2 and its inputs, owned by track Q. `general`: reference-free image quality; `tip`: tip part;
    `goal`: the operator's goal on the same scale; `alarm`: quality fell below the goal (replace the tip).
    `parts`: named numbers behind the scores (noise, tracking, chain steps); scales are track Q's."""
    line: int
    general: float | None = None
    tip: float | None = None
    goal: float | None = None
    alarm: bool = False
    parts: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Command:
    """A scan-level request from the operator or a lab agent (MCP layer), e.g. kind "set_goal",
    "exchange_tip", "stop", "continue", "diagnostic_cut"; `args` free JSON-able. `line`: when it took effect."""
    kind: str
    args: dict = field(default_factory=dict)
    line: int | None = None
    source: str = ""


@dataclass(frozen=True)
class Message:
    """Free text for the operator, e.g. level "info", "warning", "invalid_data"."""
    text: str
    level: str = "info"
    line: int | None = None
    source: str = ""


@dataclass(frozen=True)
class ScanEnd:
    """Last record of a finished scan. `reason`: "complete", "stopped", "tip_exchange", ..."""
    lines_done: int
    reason: str = "complete"


RECORD_TYPES = {"header": ScanHeader, "action": Action, "line": LineRecord, "tracker": TrackerRecord, "tip_map": TipMap,
                "event": TipEvent, "quality": QualityRecord, "command": Command, "message": Message,
                "end": ScanEnd}
_NESTED_TYPES = {"tip": TipParams, "lobe": Lobe}
_TYPE_OF = {cls: name for name, cls in {**RECORD_TYPES, **_NESTED_TYPES}.items()}
_BY_NAME = {**RECORD_TYPES, **_NESTED_TYPES}
_FREE_DICTS = frozenset({"meta", "diag", "parts", "args", "gains"})   # fields decoded as plain dicts


# ----------------------------------------------------------------------------------------------------------
# simulator step and estimator
# ----------------------------------------------------------------------------------------------------------
@runtime_checkable
class World(Protocol):
    """Something that produces scan lines: the simulator, a replayed file, an instrument."""
    header: ScanHeader

    def step(self, action: Action | None = None) -> LineRecord | None:
        """Scan the next line under `action` (None: unchanged settings). Returns None after the last line."""


@runtime_checkable
class Estimator(Protocol):
    """Tip tracker seen from outside. Deterministic; in official mode no state survives `reset`.

    Optional, not part of the protocol: `finalize() -> dict | None`, called once after the last line; may
    use the whole scan (non-causal). Keys exactly as in the official harness: "tip_radius_per_line"
    (n_lines,) > 0 and "surface" (n_lines, n_px). Adapters look it up with getattr."""

    def reset(self, header: ScanHeader) -> None: ...

    def step(self, rec: LineRecord) -> TrackerRecord: ...


# ----------------------------------------------------------------------------------------------------------
# JSON form
# ----------------------------------------------------------------------------------------------------------
def _enc(o: Any, dtype: str):
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.ndarray):
        a = np.ascontiguousarray(o, dtype=np.dtype(dtype) if o.dtype.kind == "f" else o.dtype.newbyteorder("<"))
        return {"__nd__": a.dtype.str, "shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode("ascii")}
    if is_dataclass(o) and not isinstance(o, type):
        out = {"type": _TYPE_OF[type(o)]}
        out.update({f.name: _enc(getattr(o, f.name), dtype) for f in fields(o)})
        return out
    if isinstance(o, dict):
        return {str(k): _enc(v, dtype) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_enc(v, dtype) for v in o]
    raise TypeError(f"cannot put {type(o).__name__} into a log record")


def _dec(o: Any, free: bool = False):
    if isinstance(o, list):
        return [_dec(v, free) for v in o]
    if not isinstance(o, dict):
        return o
    if "__nd__" in o:
        a = np.frombuffer(base64.b64decode(o["b64"]), dtype=np.dtype(o["__nd__"])).reshape(o["shape"])
        return a.astype(a.dtype.newbyteorder("="))       # own, writable copy in native byte order
    if not free and o.get("type") in _BY_NAME:
        cls = _BY_NAME[o["type"]]
        known = {f.name for f in fields(cls)}
        return cls(**{k: _dec(v, k in _FREE_DICTS) for k, v in o.items() if k in known})
    return {k: _dec(v, free) for k, v in o.items()}


def to_json(record, *, array_dtype: str = "<f4") -> dict:
    """Record -> JSON-able dict with a "type" key. Float arrays are stored as `array_dtype` ("<f4" keeps
    0.01 pm at 100 nm; use "<f8" for a lossless log)."""
    if type(record) not in _TYPE_OF:
        raise TypeError(f"{type(record).__name__} is not a log record")
    return _enc(record, array_dtype)


def from_json(obj: dict):
    """Inverse of `to_json`. Unknown fields are ignored (newer writers); unknown record types come back as
    plain dicts."""
    return _dec(obj)


def dumps(record, *, array_dtype: str = "<f4") -> str:
    """One log line (no newline), strict JSON."""
    return json.dumps(to_json(record, array_dtype=array_dtype), allow_nan=False, separators=(",", ":"))


def loads(line: str):
    return from_json(json.loads(line))
