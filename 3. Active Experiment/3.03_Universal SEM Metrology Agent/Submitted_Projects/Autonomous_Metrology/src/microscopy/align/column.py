"""Column alignment: steer the electron beam straight down the microscope column.

WHY: a challenge starts with the beam badly off-axis. Only ~4 % of the electrons reach the sample, so the
image is mostly noise, and autofocus, locate and measure cannot work on noise. This has to run first.

WHAT we fix (each part has a meter that says how wrong it is):

    part              knobs                  meter (from readouts)                     goal
    gun               gtX gtY gsX gsY        gunTransmission: share of beam arriving   1.0
    aperture          apX apY                wobble_px: image swing while wobbling     0
    stigmator centre  scX scY                stig_shift_px: image shift on stigmating  0

HOW: each meter follows a known formula, so a few readings are enough to calculate the best setting and jump
there. The formulas were checked against every reading of the scored runs of 2026-12-17 (runs/live-traces):

    gun     T = exp(-((gtX-a)^2 + (gtY-b)^2) / 0.06 - ((gsX-c)^2 + (gsY-d)^2) / 0.10), peak exactly 1
            (17 of 17 rounds; the offline fake uses 0.05 for all four knobs)
    meters  reading = s * distance from the target setting, rounded to 0.1 px; s differs per challenge
            (wobble 21-30 px per knob unit, stig shift 4.5-9; 58 of 58 series fit within the rounding)

Every write costs one request and every reading another (the reply to a set carries no readouts), and both count
in the score, so all three parts are probed in the SAME writes: write 1 steps gtX, apX and scX, write 2 steps gtY,
apY and scY, and so on. That needs each meter to read only its own knobs. Measured: wobble did not change when the
stigmator centre moved (15 of 15 scored runs); the rest is unverified, so a part that misses afterwards is aligned
again on its own.

Cost on the real microscope (replayed on the fitted real meters): 4-5 writes and 9-11 requests in all.
The auto procedures (autoSource, autoLens, ...) are LOCKED in scored runs, so they are never used here.
Not done here: stigX/stigY (astigmatism). They have no meter; they need a sharpness search after autofocus.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from microscopy import config, trace
from microscopy.instrument import Instrument
from microscopy.instrument.panel import parse_panel
from microscopy.outage import keep_trying

GUN_KNOBS = ("gtX", "gtY", "gsX", "gsY")  # source tilt x/y, source shift x/y
APERTURE_KNOBS = ("apX", "apY")
STIG_CENTRE_KNOBS = ("scX", "scY")
PARTS = ("gun", "aperture", "stig_centre")
ALL_KNOBS = GUN_KNOBS + APERTURE_KNOBS + STIG_CENTRE_KNOBS

KNOB_LIM = 1.0  # all these knobs run from -1 to 1 (no physical unit)
MIN_TRANSMISSION = 1e-6  # floor so that log() never sees zero


# ---- reading the meters ---------------------------------------------------
def gun_transmission(ro: dict) -> float | None:
    """Share of the beam that arrives, 0 to 1. None if this session does not report it."""
    if ro.get("gunTransmission") is not None:
        return float(ro["gunTransmission"])
    pct = parse_panel(ro)["gun_pct"]  # fallback: the same number, but rounded to whole percent
    return None if pct is None else pct / 100.0


def settled_readouts(inst: Instrument, frame_time_s: float) -> dict:
    """Readouts after one full frame of instrument time.

    WHY: the panel texts (wobble, stig shift) are not recomputed when a knob changes. In the sandbox they stayed
    at one value for 9 different settings and changed only after the microscope's clock had moved on. The clock
    only moves when we wait. A wait is free (not a write) and returns the readouts, so this costs one request,
    like a plain read. gunTransmission updates at once and does not need it.
    """
    out = inst.wait(frame_time_s + config.PANEL_SETTLE_MARGIN_S)
    return out["readouts"] if "readouts" in out else inst.readouts()


def settled_state(inst: Instrument, frame_time_s: float | None = None) -> dict:
    """{"readouts", "controls"} with the panel meters fresh, normally in ONE request (the wait reply has both).

    Without a known frame time it waits ALIGN_FIRST_WAIT_S, longer than any challenge's start frame; if this
    microscope's frame is longer still, it waits once more.
    """
    wait_s = config.ALIGN_FIRST_WAIT_S if frame_time_s is None else frame_time_s + config.PANEL_SETTLE_MARGIN_S
    out = inst.wait(wait_s)
    if "readouts" not in out or "controls" not in out:
        return inst.state()
    if frame_time_s is None and _frame_time(out["readouts"]) + config.PANEL_SETTLE_MARGIN_S > wait_s:
        return settled_state(inst, _frame_time(out["readouts"]))
    return {"readouts": out["readouts"], "controls": out["controls"]}


def _frame_time(ro: dict) -> float:
    return float(ro.get("frameTime") or 1.0)


def _log_t(value: float) -> float:
    """log of a transmission reading; a missing (NaN) or zero reading counts as no beam."""
    return math.log(value) if value > MIN_TRANSMISSION else math.log(MIN_TRANSMISSION)


def _knobs_at(controls: dict, knobs: tuple[str, ...]) -> np.ndarray | None:
    if any(controls.get(k) is None for k in knobs):
        return None
    return np.array([float(controls[k]) for k in knobs])


# ---- the maths (no microscope needed, so easy to test) --------------------
def parabola_peak_offset(left: float, mid: float, right: float, step: float) -> float:
    """How far from `mid` the peak is, given three values spaced `step` apart.

    Three points define one parabola, and its top has a closed formula. If the points do not curve downwards
    there is no peak between them, so just step towards the higher side.
    """
    curvature = left - 2.0 * mid + right
    if curvature >= -1e-9:
        return 0.0 if left == right else math.copysign(step, right - left)
    return step * (left - right) / (2.0 * curvature)


def gun_peak_offsets(mid_log: float, plus_logs: np.ndarray, step: float, widths: np.ndarray) -> np.ndarray:
    """How far each knob is from the peak, from ONE reading `step` above the current setting per knob.

    log T is a sum of parabolas -(x_i - t_i)^2 / w_i. If the widths w_i are known, one step along knob i
    changes log T by (2 * step * e_i - step^2) / w_i, where e_i = t_i - x_i is the distance to the peak, so
    e_i = (w_i * change / step + step) / 2. Two readings per knob are needed only when w_i is unknown.
    """
    return (np.asarray(widths) * (np.asarray(plus_logs) - mid_log) / step + step) / 2.0


def gun_last_offset(mid_log: float, offsets: np.ndarray, widths: np.ndarray, last_width: float) -> float:
    """Size (not sign) of the last knob's distance to the peak, with no reading along it.

    The peak is exactly T = 1, so log T here = -sum(e_i^2 / w_i) over all knobs: what the other knobs do not
    explain belongs to the last one.
    """
    rest = -mid_log - float(np.sum(np.asarray(offsets) ** 2 / np.asarray(widths)))
    return math.sqrt(max(rest, 0.0) * last_width)


def gun_width(left_log: float, mid_log: float, right_log: float, step: float) -> float | None:
    """Width w of log T = -(x - t)^2 / w + const from three readings `step` apart; None if they do not curve down."""
    curvature = left_log - 2.0 * mid_log + right_log
    return None if curvature >= -1e-9 else -2.0 * step * step / curvature


def zero_of_distance_meter(points: np.ndarray, values: np.ndarray) -> np.ndarray | None:
    """Find the (x, y) where a "distance from the target" meter would read zero (linear, 4 or more readings).

    The meter gives a distance but no direction. Like GPS: distances measured from several known points
    pin down one location. With an unknown meter scale s and target (tx, ty):

        m^2 = s^2 * ((x - tx)^2 + (y - ty)^2)  =  a*(x^2 + y^2) + bx*x + by*y + c

    The right-hand side is linear in a, bx, by, c, so least squares solves it from 4 or more points.
    The target is then (-bx / 2a, -by / 2a). Returns None if the readings do not fit that shape.
    Squaring blows up the 0.1 px rounding, so this is only a starting point for `fit_distance_meter`.
    """
    x, y = points[:, 0], points[:, 1]
    design = np.column_stack([x**2 + y**2, x, y, np.ones_like(x)])
    (a, bx, by, _), _, rank, _ = np.linalg.lstsq(design, values**2, rcond=None)
    if rank < 4 or a <= 1e-9:
        return None
    return np.array([-bx / (2 * a), -by / (2 * a)])


def distance_meter_candidates(points: np.ndarray, values: np.ndarray) -> list[np.ndarray]:
    """Every target (x, y) that explains exactly three readings of a distance meter with unknown scale.

    Same equation as `zero_of_distance_meter`, but with 3 readings for its 4 unknowns (a, bx, by, c): they
    lie on a line, and c = (bx^2 + by^2) / 4a (the target really is a point) picks at most two of them.
    """
    x, y = points[:, 0], points[:, 1]
    design = np.column_stack([x**2 + y**2, x, y, np.ones_like(x)])
    if np.linalg.matrix_rank(design) < 3:
        return []
    base = np.linalg.lstsq(design, values**2, rcond=None)[0]
    line = np.linalg.svd(design)[2][-1]  # direction in (a, bx, by, c) that leaves all 3 readings unchanged

    def excess(v: np.ndarray) -> float:  # 4ac - bx^2 - by^2, zero when (a, bx, by, c) is a real point
        return 4 * v[0] * v[3] - v[1] ** 2 - v[2] ** 2

    # excess(base + l * line) is a quadratic in l; get its 3 coefficients from 3 evaluations
    e0, e1, em = excess(base), excess(base + line), excess(base - line)
    out = []
    for root in np.roots([(e1 + em) / 2 - e0, (e1 - em) / 2, e0]):
        if abs(root.imag) < 1e-9:
            a, bx, by, _ = base + root.real * line
            if a > 1e-9:
                out.append(np.array([-bx / (2 * a), -by / (2 * a)]))
    return out


def fit_distance_meter(points: np.ndarray, values: np.ndarray) -> np.ndarray | None:
    """Best target (x, y) for readings m = s * |p - target| (s unknown), or None if they do not fit.

    Fits m itself (not m^2), so the 0.1 px rounding weighs the same on every reading. On the 58 recorded real
    meter series this lands at 0.0-0.2 px after the first jump, where the old m^2 solution landed at up to 1.5 px.
    Three readings give two exact answers: the true target, and a spurious one inside the cluster of probe
    points (58 of 58 real series), so the one farther from the probes wins; the next reading settles it anyway.
    """
    ok = np.isfinite(values)
    points, values = points[ok], values[ok]
    if len(values) < 3:
        return None
    candidates = distance_meter_candidates(points[:3], values[:3])
    if len(values) == 3:
        centre = points.mean(axis=0)
        return max(candidates, key=lambda t: float(np.linalg.norm(t - centre)), default=None)

    def misfit(v: np.ndarray) -> np.ndarray:
        return v[0] * np.hypot(points[:, 0] - v[1], points[:, 1] - v[2]) - values

    starts = [*candidates, points[int(np.argmin(values))]]
    linear = zero_of_distance_meter(points, values)
    if linear is not None:
        starts.append(linear)
    best = None
    for t0 in starts:
        dist = np.hypot(points[:, 0] - t0[0], points[:, 1] - t0[1])
        s0 = max(float(values.max()), 0.1) / max(float(dist.max()), 1e-3)
        fit = least_squares(misfit, [s0, *t0])
        if fit.x[0] > 0 and (best is None or fit.cost < best.cost):
            best = fit
    return None if best is None else best.x[1:]


# ---- one part = knobs + meter + every reading so far ----------------------
@dataclass(eq=False)
class _Part:
    """The last point is where the knobs are now."""

    meter: str  # name in the trace; for the panel meters also the key in parse_panel()
    knobs: tuple[str, ...]
    read: Callable[[dict], float | None]
    higher_wins: bool
    good_enough: float
    points: list[np.ndarray] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    frozen: bool = False

    def best(self) -> tuple[np.ndarray, float]:
        v = np.array(self.values) * (1.0 if self.higher_wins else -1.0)
        i = int(np.nanargmax(v)) if np.isfinite(v).any() else 0
        return self.points[i], float(self.values[i])

    def done(self) -> bool:
        value = self.best()[1]
        return self.frozen or (value >= self.good_enough if self.higher_wins else value <= self.good_enough)

    def last(self) -> float:
        return self.values[-1]


def _gun_part() -> _Part:
    return _Part("gun_transmission", GUN_KNOBS, gun_transmission, True, config.GUN_GOOD_ENOUGH)


def _meter_part(name: str) -> _Part:
    knobs, good = {"aperture": (APERTURE_KNOBS, config.WOBBLE_GOOD_ENOUGH_PX),
                   "stig_centre": (STIG_CENTRE_KNOBS, config.STIG_SHIFT_GOOD_ENOUGH_PX)}[name]
    meter = "wobble_px" if name == "aperture" else "stig_shift_px"
    return _Part(meter, knobs, lambda ro: parse_panel(ro)[meter], False, good)


# ---- what each part probes next (generators: yield a setting, the reading is then part.last()) -------
def _gun_plan(part: _Part, rounds: bool) -> Iterator[np.ndarray]:
    """Steps on 3 knobs, then jump: the known widths give 3 offsets and the size of the 4th (2 candidates).

    4 writes if the first candidate is right, 5 if the second is. If the readings do not follow the known
    widths (another microscope, e.g. the offline fake), the widths are measured and then the old parabola
    rounds run as the last resort.
    """
    step = config.GUN_STEP
    widths = np.array([config.GUN_WIDTH_TILT] * 2 + [config.GUN_WIDTH_SHIFT] * 2)
    base = np.clip(part.points[0], -KNOB_LIM + step, KNOB_LIM - step)  # room for a step either way
    if not np.array_equal(base, part.points[0]):
        yield base
    mid = _log_t(part.last())
    unit = np.eye(len(GUN_KNOBS)) * step
    plus = []
    for i in range(3):
        yield base + unit[i]
        plus.append(_log_t(part.last()))
    offsets = gun_peak_offsets(mid, np.array(plus), step, widths[:3])
    last = gun_last_offset(mid, offsets, widths[:3], widths[3])
    first = _gun_target(base, np.append(offsets, last))
    before = part.best()[1]
    yield first
    _trace_gun(part, "known widths", before)
    if part.done():
        return
    # The other candidate lies 2 * last away along gsY. If the widths are right, the miss reads exactly that.
    if not np.array_equal(first, base + np.append(offsets, last)) or last < 1e-3:
        model_holds = False
    else:
        expected = -((2 * last) ** 2) / widths[3]
        model_holds = abs(_log_t(part.last()) - expected) <= 0.05 * max(1.0, abs(expected))
    if model_holds:
        yield _gun_target(base, np.append(offsets, -last))
        _trace_gun(part, "known widths, other sign", before)
        if part.done():
            return
    # Not these widths: measure one per knob pair (tilt and shift each share one, real and fake alike).
    yield base + unit[3]
    plus.append(_log_t(part.last()))
    minus = {}
    for i in (0, 2):
        yield base - unit[i]
        minus[i] = _log_t(part.last())
    tilt, shift = (gun_width(minus[i], mid, plus[i], step) for i in (0, 2))
    if tilt is not None and shift is not None:
        before = part.best()[1]
        yield _gun_target(base, gun_peak_offsets(mid, np.array(plus), step, np.array([tilt, tilt, shift, shift])))
        _trace_gun(part, "measured widths", before)
    if rounds:
        yield from _gun_rounds(part)


def _gun_target(base: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    # Far-off readings can overshoot, so limit the jump; what is left is corrected afterwards.
    return np.clip(base + np.clip(offsets, -config.GUN_MAX_JUMP, config.GUN_MAX_JUMP), -KNOB_LIM, KNOB_LIM)


def _trace_gun(part: _Part, model: str, before: float) -> None:
    trace.emit("align", "gun_round", params={"round": model, "before": before, "after": part.best()[1]},
               why=f"gun ({model}): beam current {before:.0%} -> {part.best()[1]:.0%}")


def _gun_rounds(part: _Part) -> Iterator[np.ndarray]:
    """Last resort: each knob one step left and right of the best point, then jump to the calculated peak."""
    step = config.GUN_STEP
    for round_ in range(config.GUN_MAX_ROUNDS):
        if part.done():
            return
        best_p, before = part.best()
        base = np.clip(best_p, -KNOB_LIM + step, KNOB_LIM - step)
        mid = before
        if not np.array_equal(base, best_p):
            yield base
            mid = part.last()
        jump = np.zeros(len(GUN_KNOBS))
        for i in range(len(GUN_KNOBS)):
            logs = []
            for side in (-step, step):
                yield base + np.eye(len(GUN_KNOBS))[i] * side
                logs.append(_log_t(part.last()))
            jump[i] = parabola_peak_offset(logs[0], _log_t(mid), logs[1], step)
        yield _gun_target(base, jump)
        _trace_gun(part, f"parabola round {round_}", before)
        if part.best()[1] - before < config.GUN_MIN_GAIN:
            step /= 2  # no real progress: look closer around the best point


def _meter_plan(part: _Part) -> Iterator[np.ndarray]:
    """One step on each knob (with the start reading: 3 readings for target x, y and the meter's scale), then
    jump to the fitted target, refitting with every reading so far, until the meter reads good enough."""
    step = config.METER_STEP
    for axis in range(2):
        p = part.points[0].copy()
        p[axis] += step if p[axis] + step <= KNOB_LIM else -step
        yield p
    v = np.array(part.values)
    if np.isfinite(v).all() and np.ptp(v) == 0:  # more probes would only waste writes
        part.frozen = True
        trace.emit("align", "meter_frozen", params={"meter": part.meter, "reading": part.values[0]},
                   why=f"{part.meter} stayed at {part.values[0]:.1f} px whatever the knobs did: cannot align with it")
        return
    for round_ in range(config.METER_MAX_JUMPS):
        if part.done():
            return
        target = fit_distance_meter(np.array(part.points), np.array(part.values))
        if target is None and len(part.points) == 3:  # rounding left no exact answer: read the other side too
            target = part.points[0] - (part.points[1] - part.points[0])
        if target is None:
            return
        before = part.best()[1]
        yield np.clip(target, -KNOB_LIM, KNOB_LIM)
        trace.emit("align", "meter_round",
                   params={"meter": part.meter, "round": round_, "before": before, "after": part.best()[1]},
                   why=f"{part.meter}: {before:.1f} -> {part.best()[1]:.1f} px")


# ---- running the plans together -------------------------------------------
def _run(inst: Instrument, parts: list[_Part], state: dict, frame_s: float, stop_at_writes: int) -> dict:
    """Start every part from `state` (settled), run their plans with shared writes (1 write + 1 settled read
    per step), leave each on its best reading. Returns settled readouts for the knobs as they are left.
    Stops probing once inst.ledger.writes reaches `stop_at_writes` (the last write puts the best settings back)."""
    plans = {}
    for part in parts:
        p, value = _knobs_at(state["controls"], part.knobs), part.read(state["readouts"])
        if p is None or value is None:  # this session has no such meter: leave the part alone
            continue
        part.points, part.values = [p], [float(value)]
        if not part.done():
            # The gun's last-resort rounds only run when it is aligned on its own (see align_column).
            plans[part] = _gun_plan(part, rounds=len(parts) == 1) if part.knobs == GUN_KNOBS else _meter_plan(part)
    ro = state["readouts"]
    pending = {part: s for part, plan in plans.items() if (s := next(plan, None)) is not None}
    while pending and inst.ledger.writes < stop_at_writes:
        ro = _probe(inst, pending, frame_s)
        pending = {part: s for part, s in ((part, next(plans[part], None)) for part in pending) if s is not None}
    back = {part: part.best()[0] for part in parts if part.points and not np.array_equal(part.best()[0],
                                                                                         part.points[-1])}
    if back:  # leave every part on its best reading; the readouts we have are for other settings, so re-read
        values = {k: float(v) for part, p in back.items() for k, v in zip(part.knobs, p, strict=True)}
        keep_trying(lambda: inst.set(**values), "alignment final setting")
        for part, p in back.items():
            part.points.append(p)
            part.values.append(part.best()[1])
        ro = keep_trying(lambda: settled_readouts(inst, frame_s), "meters at the best setting")
    return ro


def _probe(inst: Instrument, settings: dict[_Part, np.ndarray], frame_s: float) -> dict:
    """Set the knobs of several parts in ONE write, wait a frame, read every meter. Returns those readouts."""
    values = {k: float(v) for part, p in settings.items() for k, v in zip(part.knobs, p, strict=True)}

    def set_and_read() -> dict:
        inst.set(**values)
        return settled_readouts(inst, frame_s)

    ro = keep_trying(set_and_read, "alignment probe")
    for part, p in settings.items():
        reading = part.read(ro)
        reading = math.nan if reading is None else float(reading)
        part.points.append(np.asarray(p, dtype=float))
        part.values.append(reading)
        # Every reading goes in the trace: plotting them shows whether the real meter has the shape we assume.
        trace.emit("align", "probe", params={"meter": part.meter, "reading": reading,
                                             **dict(zip(part.knobs, map(float, p), strict=True))})
    return ro


def _good_now(part: _Part, ro: dict) -> bool:
    """Is this part good enough on readouts taken for the knobs as they are now? (No reading: nothing to do.)"""
    value = part.read(ro)
    if value is None:
        return True
    return value >= part.good_enough if part.higher_wins else value <= part.good_enough


# ---- public entry points --------------------------------------------------
def align_gun(inst: Instrument, state: dict | None = None) -> float | None:
    """Gun only. Returns the final transmission (None: no meter)."""
    state = state or settled_state(inst)
    part = _gun_part()
    _run(inst, [part], state, _frame_time(state["readouts"]), inst.ledger.writes + config.ALIGN_MAX_WRITES)
    return part.best()[1] if part.points else None


def align_column(inst: Instrument, start: dict | None = None, state: dict | None = None,
                 parts: tuple[str, ...] = PARTS) -> dict:
    """Align gun, aperture and stigmator centre. Returns the panel meters afterwards (also an agent tool).

    start: knob values to try first (e.g. recorded in an earlier run of the same challenge). They are set in
        one write and read once; if every meter is then good enough, that is all (1 write, 2 requests).
    state: settled {"readouts", "controls"} the caller already has (ensure_imaging returns one), saves a request.
    parts: which of PARTS to align. A part whose meter is missing is left untouched.
    """
    stop_at = inst.ledger.writes + config.ALIGN_MAX_WRITES
    frame_s = None if state is None else _frame_time(state["readouts"])
    if start:
        values = {k: float(v) for k, v in start.items() if k in ALL_KNOBS}
        state = keep_trying(lambda: (inst.set(**values), settled_state(inst, frame_s))[1], "start setting")
        trace.emit("align", "start_setting", params=values, why="trying the given knob values first")
    elif state is None:
        state = keep_trying(lambda: settled_state(inst), "panel meters")
    frame_s = _frame_time(state["readouts"])
    todo = [_gun_part()] if "gun" in parts else []
    todo += [_meter_part(name) for name in ("aperture", "stig_centre") if name in parts]
    ro = _run(inst, todo, state, frame_s, stop_at)
    # Parts share writes, which assumes each meter reads only its own knobs (checked only for wobble vs the
    # stigmator centre). Check every part on the final readouts; one that misses is aligned again on its own
    # with the others fixed (panel meters first, then the gun, which then also gets its last-resort rounds).
    controls = dict(state["controls"])
    for _ in range(2):
        controls.update({k: v for part in todo if part.points for k, v in zip(part.knobs, part.points[-1])})
        missing = [part for part in todo if part.points and not part.frozen and not _good_now(part, ro)]
        for part in sorted(missing, key=lambda p: p.knobs == GUN_KNOBS):
            if inst.ledger.writes >= stop_at:
                break
            trace.emit("align", "part_alone", params={"meter": part.meter, "reading": part.read(ro)},
                       why=f"{part.meter} still {part.read(ro)}: aligning it on its own")
            alone = _gun_part() if part.knobs == GUN_KNOBS else _meter_part(
                "aperture" if part.knobs == APERTURE_KNOBS else "stig_centre")
            ro = _run(inst, [alone], {"readouts": ro, "controls": controls}, frame_s, stop_at)
            todo[todo.index(part)] = alone
            controls.update({k: v for k, v in zip(alone.knobs, alone.points[-1])} if alone.points else {})
        if not missing:
            break
    meters = parse_panel(ro)
    trace.emit("align", "align_column", params=meters,
               why=f"column aligned: gun {meters['gun_pct']} %, wobble {meters['wobble_px']} px, "
                   f"stig shift {meters['stig_shift_px']} px")
    return meters
