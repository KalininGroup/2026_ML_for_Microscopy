"""Speed planner: slow the tip where the surface is difficult, speed up where it is flat. Gains stay fixed.

    planner = SpeedPlanner(target_error_nm=1.0)          # line rate adapts until the image error is 1 nm rms
    planner = SpeedPlanner(line_rate_hz=8.0)             # fixed time per line, only redistributed
    planner.reset(world.header)
    last = None
    for k in range(world.header.n_lines):
        last = world.step(planner.plan(k, last))

Planning uses recorded data only: heights, error channel, setpoint, and the dwell times the planner itself
commanded. It never sees the true surface, the gains or the sample class.

The rule, for line k from line k - 1
1. Surface estimate. In contact, height + error is the surface, also where the feedback lags. Off the surface
   (the tip parachutes behind a steep descent) it is too high. A descent in one direction is a climb in the
   other, so the smaller of the trace's and the retrace's value is right wherever one of them had contact.
   Where both agree within the noise (known from their difference) they are averaged.
2. Loop speed. The integral gain follows from the data: height change = Ki * error * time (least squares over
   the lines so far).
3. Value of time. A first-order model of the loop (time constant 1 / Ki, fall rate limited to Ki * setpoint)
   predicts the height error on the estimated surface, and how much the squared error drops when pixel i gets
   1 % more time. Each direction has its own values: a descent needs time behind the edge on the way down.
4. Motion. Straight edges that cross the fast axis at an angle move sideways by a fixed number of pixels per line.
   The shift that best maps the previous lines onto each other is applied if it clearly helps. What is left is
   covered by widening: the value is spread to the largest within `widen_px` pixels.
   Hindsight guard: every line is planned with each widening and also at the best constant speed; each candidate is
   scored on the surface then found, and the one with the lowest score over the last ~10 lines is used.
5. Allocation. Time is optimal when the last millisecond is worth the same everywhere, so every pixel's dwell is
   moved until value / dwell equals one price (nm^2 per s), by a damped fixed point, within the limits: dwell
   between `dwell_min_s` and `dwell_max_s`, and at most a factor `max_ratio` between neighbouring pixels.
   Fixed-time mode: the price is whatever fills the line time. Target mode: one price for the whole image,
   solved after every line from the errors and prices of all lines so far; flat lines then finish sooner.

Limits of the idea. A feature that starts in line k is not in line k - 1. The planner then meets it at the speed
chosen for flat ground; `value_floor` and `dwell_min_s` bound that speed. `contracts.Action` covers trace and
retrace together, so the retrace cannot use its own trace, and both directions get the same time.
Edges nearly parallel to the fast axis jump sideways by many pixels per line and are often missed, unless the
whole line moves together (step 4).
Assumes trace and retrace are aligned to within `widen_px` pixels, and an integral-dominated contact-mode loop.

Baselines: `ConstantSpeed`, and `NguyenRule` (Actuators 14:262, 2025).
Self-check, from the repo root: `conda run -n microhack python -m copilot.control.speed`.
"""
from __future__ import annotations

import math

import numba
import numpy as np

from copilot.contracts import Action, LineRecord, ScanHeader

__all__ = ["SpeedPlanner", "ConstantSpeed", "NguyenRule", "DWELL_MIN_S", "surface_estimate",
           "time_value", "allocate"]

POWER = 0.7                    # squared error ~ price^POWER along the best trade-off (between the two regimes of the loop)
DWELL_MIN_S = 25e-6            # fastest pixel, for every method (the simulator's controller needs 20 us)


# ----------------------------------------------------------------------------------------------------------
# model of the loop and the value of time
# ----------------------------------------------------------------------------------------------------------
@numba.njit(cache=True)
def _value_kernel(h, dw, ki, sp, out):
    """h, dw in travel order. out[i] = -d(sum y^2) / d(log dw[i]), y = h - z (model). Returns sum y^2."""
    n = h.size
    y = np.zeros(n)
    dy = np.zeros(n)                                      # d y[i] / d y[i-1]
    dt_ = np.zeros(n)                                     # d y[i] / d (time from centre i-1 to centre i)
    tot = 0.0
    for i in range(1, n):
        dt = 0.5 * (dw[i - 1] + dw[i])
        dh = h[i] - h[i - 1]
        a = math.exp(-dt * ki)
        g = (1.0 - a) / (ki * dt)
        lin = a * y[i - 1] + dh * g
        fall = y[i - 1] + dh + sp * ki * dt               # out of contact z falls at sp * ki
        if lin <= fall:
            y[i] = lin
            dy[i] = a
            dt_[i] = -a * ki * y[i - 1] + dh * (a - g) / dt
        else:
            y[i] = fall
            dy[i] = 1.0
            dt_[i] = sp * ki
        tot += y[i] * y[i]
    adj = 0.0
    out[:] = 0.0
    for i in range(n - 1, 0, -1):
        adj += 2.0 * y[i]
        g = -0.5 * adj * dt_[i]
        out[i] += g * dw[i]
        out[i - 1] += g * dw[i - 1]
        adj *= dy[i]
    return tot


@numba.njit(cache=True)
def time_value(h, dwell, ki, setpoint_nm):
    """(value, sum of squared errors). value (2, n) by position: how much the summed squared height error (nm^2)
    falls per relative increase of each pixel's dwell. h: surface (n,), dwell (2, n) in seconds by position."""
    out = np.empty_like(dwell)
    tot = _value_kernel(h, dwell[0], ki, setpoint_nm, out[0])
    tmp = np.empty(h.size)
    tot += _value_kernel(h[::-1], dwell[1][::-1], ki, setpoint_nm, tmp)
    out[1] = tmp[::-1]
    return out, tot


@numba.njit(cache=True)
def _limit_ratio(d, ratio):
    """Smallest profile >= d whose neighbours differ by at most the factor `ratio` (slowing down wins)."""
    for k in range(d.shape[0]):
        for i in range(1, d.shape[1]):
            d[k, i] = max(d[k, i], d[k, i - 1] / ratio)
        for i in range(d.shape[1] - 2, -1, -1):
            d[k, i] = max(d[k, i], d[k, i + 1] / ratio)


@numba.njit(cache=True)
def _fit_time(d, t_dir, lo, hi):
    """Scale each direction in place, inside [lo, hi], so that it takes t_dir. Keeps the neighbour-ratio limit."""
    n = d.shape[1]
    t_dir = min(max(t_dir, n * lo), n * hi)
    for k in range(d.shape[0]):
        a, b = math.log(lo / d[k].max()), math.log(hi / d[k].min())
        for _ in range(30):
            m = 0.5 * (a + b)
            f = math.exp(m)
            s = 0.0
            for i in range(n):
                s += min(max(d[k, i] * f, lo), hi)
            if s < t_dir:
                a = m
            else:
                b = m
        f = math.exp(b)
        for i in range(n):
            d[k, i] = min(max(d[k, i] * f, lo), hi)


@numba.njit(cache=True)
def allocate(h, ki, sp, start, price, t_dir, lo, hi, ratio, n_iter, floor, widen):
    """Dwell profile (2, n) with value / dwell = price everywhere (price > 0), or with the time t_dir per
    direction (price = 0), within the limits. Both directions take the same time (the contract's constraint).

    Damped fixed point d <- d (value / (price d))^0.3 from two starts, `start` and a constant slow speed: behind a
    steep descent the problem has two optima (wait for the tip to land, or give up on the stretch). Of the
    profiles of the last iterations the one with the lowest error + price * time is returned.
    widen: value is spread to the maximum within +- widen pixels.
    """
    n = h.size
    best = np.inf
    out = start.copy()
    for s in range(2):
        d = start.copy()
        if s == 1:
            d[:] = t_dir / n if price <= 0 else min(hi, max(lo, 1.0 / n))
        for it in range(n_iter + 1):
            g, err = time_value(h, d, ki, sp)
            if it > n_iter // 2:
                cost = err + price * d.sum()
                if cost < best:
                    best = cost
                    out[:] = d
            if it == n_iter:
                break
            new = np.empty_like(d)
            for k in range(2):
                for i in range(n):
                    v = floor
                    for j in range(max(0, i - widen), min(n, i + widen + 1)):
                        v = max(v, g[k, j])
                    q = v / d[k, i] / (price if price > 0 else 1.0)
                    new[k, i] = d[k, i] * q ** 0.3
                    if price > 0:
                        new[k, i] = min(max(new[k, i], lo), hi)
            if price <= 0:
                _fit_time(new, t_dir, lo, hi)
            _limit_ratio(new, ratio)
            _fit_time(new, t_dir if price <= 0 else 0.5 * new.sum(), lo, hi)
            d = new
    return out


@numba.njit(cache=True)
def best_uniform(h, ki, sp, price, lo, hi):
    """The constant dwell with the lowest error + price * time (grid of 24 speeds)."""
    best, arg = np.inf, lo
    for j in range(24):
        d = lo * (hi / lo) ** (j / 23)
        _, err = time_value(h, np.full((2, h.size), d), ki, sp)
        cost = err + price * 2 * h.size * d
        if cost < best:
            best, arg = cost, d
    return np.full((2, h.size), arg)


# ----------------------------------------------------------------------------------------------------------
# what the recorded data says
# ----------------------------------------------------------------------------------------------------------
def surface_estimate(rec: LineRecord, dwell) -> tuple:
    """(surface, mean squared height error) of a line from recorded data only (module docstring, step 1).

    Trace and retrace see the same surface, so their difference in height + error gives the sensor noise, with
    variance ~ 1 / dwell. Where they agree within the noise they are averaged, elsewhere the smaller one counts.
    The squared error (nm^2, line mean removed, both directions) has this noise subtracted."""
    a, b = rec.height_trace + rec.error_trace, rec.height_retrace + rec.error_retrace
    diff = a - b
    var = 1 / dwell[0] + 1 / dwell[1]                     # of the difference, in units of the noise density
    u = diff / np.sqrt(var)
    density = (1.4826 * float(np.median(np.abs(u - np.median(u))))) ** 2
    lost = np.abs(diff - np.median(diff)) > 4 * np.sqrt(density * var)
    s = np.where(lost, np.minimum(a, b), 0.5 * (a + b))
    noise = density * float(np.mean(np.where(lost, 0.5 * var, 0.25 * var)))
    err = 0.5 * float(np.var(rec.height_trace - s) + np.var(rec.height_retrace - s)) - noise
    return s, max(err, 0.05 * noise, 1e-8)


@numba.njit(cache=True)
def _shift_cost(now, before, out):
    """out[j] = mean squared difference of now[x] and before[x - d], d = j - m, on the common pixels."""
    n, m = now.size, (out.size - 1) // 2
    for j in range(out.size):
        d = j - m
        acc = 0.0
        for x in range(max(0, d), min(n, n + d)):
            acc += (now[x] - before[x - d]) ** 2
        out[j] = acc / (n - abs(d))


def _setpoint(rec: LineRecord | None, header: ScanHeader) -> float:
    if rec is not None and rec.diag.get("setpoint_nm"):
        return float(rec.diag["setpoint_nm"])
    return float(header.meta.get("loop", {}).get("setpoint_nm", 5.0))


def _action(line: int, dwell: np.ndarray) -> Action:
    return Action(line=line, line_rate_hz=1.0 / float(dwell.sum()), speed=dwell.mean() / dwell)


class SpeedPlanner:
    """See the module docstring. Give `target_error_nm` (line rate adapts), `price` (nm^2/s, the same without the
    adjustment) or `line_rate_hz` (fixed time per line). In target mode `line_rate_hz` is the start rate."""

    def __init__(self, *, target_error_nm: float | None = None, line_rate_hz: float | None = None,
                 price: float | None = None, widen_px: tuple = (2, 8), max_shift_px: int = 24, value_floor: float = 1e-3,
                 max_ratio: float = 1.3, dwell_min_s: float = DWELL_MIN_S, dwell_max_s: float = 5e-3,
                 n_iter: int = 24, start_rate_hz: float = 4.0):
        if target_error_nm is None and line_rate_hz is None and price is None:
            raise ValueError("give target_error_nm, price or line_rate_hz")
        self.target = target_error_nm
        self.fixed_price = price
        self.fixed_time = target_error_nm is None and price is None
        self.rate0 = float(line_rate_hz or start_rate_hz)
        self.widen, self.floor = tuple(int(w) for w in np.atleast_1d(widen_px)), float(value_floor)
        self.max_shift = int(max_shift_px)
        self.ratio, self.lo, self.hi, self.n_iter = float(max_ratio), dwell_min_s, dwell_max_s, int(n_iter)

    def reset(self, header: ScanHeader) -> None:
        self.header = header
        n = header.n_px
        self.dwell = np.full((2, n), min(max(0.5 / self.rate0 / n, self.lo), self.hi))
        self._xy = self._xx = 0.0                         # least squares for Ki
        self._need = 0.0                                  # sum of error / price^POWER over the lines
        self._count = 0
        self._plans = None                                # candidate profiles of the line being scanned
        self._score = np.zeros(len(self.widen) + 1)
        self.choice = 0
        self._price = self.fixed_price
        self._before = None                               # surface of the line before the last
        self._cost = np.zeros(2 * self.max_shift + 1)
        self.shift = 0
        self._frozen = False

    # a tip event may hold the plan
    def freeze(self) -> None:
        """Repeat the current speed profile until `resume` (lines are comparable around a tip event)."""
        self._frozen = True
        self._plans = self._before = None                 # the next lines have no planned predecessor

    def resume(self) -> None:
        self._frozen = False

    @property
    def ki(self) -> float:
        """Integral gain (1/s) estimated from the lines so far."""
        return min(max(self._xy / self._xx, 50.0), 1e5) if self._xx > 0 else 2000.0

    def _learn_loop(self, rec: LineRecord, dwell) -> None:
        for z, e, d, s in ((rec.height_trace, rec.error_trace, dwell[0], 1),
                           (rec.height_retrace, rec.error_retrace, dwell[1], -1)):
            de = (e[1:] * d[1:] + e[:-1] * d[:-1]) * 0.5
            dz = np.diff(z) * s
            self._xy += float(de @ dz)
            self._xx += float(de @ de)

    def _predict(self, h):
        """The next line's surface: the last one, moved on by the sideways shift per line seen so far."""
        if self._before is not None and self.max_shift > 0:
            c = np.empty_like(self._cost)
            _shift_cost(h, self._before, c)
            self._cost = 0.8 * self._cost + c
            j = int(np.argmin(self._cost))
            # only a clear improvement counts: otherwise features appear and vanish rather than move
            self.shift = j - self.max_shift if self._cost[j] < 0.5 * self._cost[self.max_shift] else 0
        self._before = h
        if self.shift == 0:
            return h
        return h[np.clip(np.arange(h.size) - self.shift, 0, h.size - 1)]

    def _start_price(self, h, ki, sp) -> float:
        """Price at which the model error on the first line meets the target."""
        a, b = math.log(1e-2), math.log(1e8)
        for _ in range(10):
            m = 0.5 * (a + b)
            d = allocate(h, ki, sp, self.dwell, math.exp(m), 0.0, self.lo, self.hi, self.ratio, self.n_iter, self.floor,
                         self.widen[0])
            if time_value(h, d, ki, sp)[1] / (2 * h.size) < self.target ** 2:
                a = m
            else:
                b = m
        return math.exp(0.5 * (a + b))

    def plan(self, line: int, last: LineRecord | None) -> Action:
        if last is None or self._frozen or last.error_trace is None or last.error_retrace is None:
            return _action(line, self.dwell)
        self._learn_loop(last, self.dwell)
        h, err = surface_estimate(last, self.dwell)
        ki, sp = self.ki, _setpoint(last, self.header)
        if self._plans is not None:                       # hindsight: which candidate suited the line best
            price = self._price or 0.0
            self._score = 0.9 * self._score + [time_value(h, d, ki, sp)[1] + price * float(d.sum()) for d in self._plans]
            self.choice = int(np.argmin(self._score))
        g, _ = time_value(h, self.dwell, ki, sp)
        top = float((g / self.dwell).max())               # a price above this has no effect on this line
        h = self._predict(h)
        price = 0.0
        if not self.fixed_time:
            if self.target is not None:
                if self._price is None:
                    self._price = self._start_price(h, ki, sp)
                else:
                    self._need += err / max(min(self._price, top), 1e-3) ** POWER
                    self._count += 1
                    self._price = (self._count * self.target ** 2 / self._need) ** (1 / POWER)
                self._price = min(max(self._price, 1e-2), 1e8)
            price = self._price
        t_dir = 0.5 / self.rate0
        self._plans = [allocate(h, ki, sp, self.dwell, price, t_dir, self.lo, self.hi, self.ratio, self.n_iter,
                                self.floor, w) for w in self.widen]
        self._plans.append(np.full_like(self.dwell, t_dir / h.size) if self.fixed_time else
                           best_uniform(h, ki, sp, price, self.lo, self.hi))
        d = self._plans[self.choice]
        self.dwell = d
        return _action(line, d)


# ----------------------------------------------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------------------------------------------
class ConstantSpeed:
    def __init__(self, line_rate_hz: float):
        self.rate = float(line_rate_hz)

    def reset(self, header: ScanHeader) -> None:
        pass

    def plan(self, line: int, last: LineRecord | None) -> Action:
        return Action(line=line, line_rate_hz=self.rate)


@numba.njit(cache=True)
def _nguyen_kernel(rough, ahead, lo, hi, step, v0, out):
    n = rough.size
    left = -1                                             # last rough pixel at or before k + ahead
    for k in range(min(ahead, n)):
        if rough[k]:
            left = k
    v = v0
    for k in range(n):
        j = k + ahead
        if j < n and rough[j]:
            left = j
        v = v - step if left >= k else v + step
        v = min(max(v, lo), hi)
        out[k] = v
    return v


class NguyenRule:
    """Rule of Nguyen et al., Actuators 14(6):262 (2025), as far as the project page records it: a height change
    |G| above `threshold_nm` (3.5 nm) marks a pixel of the previous line as rough; if any of the pixels k .. k + 12
    ahead is rough the speed drops by one step (1.5 Hz), else it rises by one step, within 5 .. 20 Hz.

    Assumed here (not recorded): G is the height difference of neighbouring pixels; the step is per pixel; the
    previous trace decides both directions, read in the direction of travel; the speed carries over from trace to
    retrace and from line to line; a local speed of f Hz means a pixel takes 0.5 / f / n seconds; the first line
    runs at the lowest speed. `scale` multiplies 5, 20 and 1.5 Hz together to trace out a time-error curve (theirs:
    1). `Action` splits the line time evenly, so each direction is rescaled to half of the rule's total.
    """

    def __init__(self, scale: float = 1.0, threshold_nm: float = 3.5, ahead_px: int = 12, lo_hz: float = 5.0,
                 hi_hz: float = 20.0, step_hz: float = 1.5):
        self.scale, self.threshold, self.ahead = float(scale), float(threshold_nm), int(ahead_px)
        self.range = (lo_hz, hi_hz, step_hz)

    def reset(self, header: ScanHeader) -> None:
        self.n = header.n_px
        self.v = self.range[0]

    def plan(self, line: int, last: LineRecord | None) -> Action:
        lo, hi, step = self.range
        f = np.full((2, self.n), lo)
        if last is not None:
            g = np.abs(np.diff(last.height_trace)) > self.threshold
            rough = np.concatenate([[False], g]) | np.concatenate([g, [False]])
            back = np.empty(self.n)
            self.v = _nguyen_kernel(rough, self.ahead, lo, hi, step, self.v, f[0])
            self.v = _nguyen_kernel(rough[::-1].copy(), self.ahead, lo, hi, step, self.v, back)
            f[1] = back[::-1]
        dwell = np.maximum(0.5 / (f * self.scale) / self.n, DWELL_MIN_S)
        _fit_time(dwell, 0.5 * float(dwell.sum()), DWELL_MIN_S, 4 * float(dwell.max()))   # the even split
        return _action(line, dwell)


# ----------------------------------------------------------------------------------------------------------
# self-check
# ----------------------------------------------------------------------------------------------------------
def _self_check() -> int:
    import time

    from copilot.samples.microstructure import edge_mask, microstructure_surface
    from copilot.samples.scan import sample_world
    from copilot.sim.afm_sim import LoopParams

    t_all = time.perf_counter()
    fails: list[str] = []

    def report(tag: str, ok: bool, text: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    shape, px, tilt = (64, 512), 2.0, 20.0                # edges cross the fast axis; `bench` draws all angles

    def scan(ctl, kind="lines", seed=3, ki=4000.0, surface=None):
        """Through `World.step`. Returns actions, records, dwell (line, direction, pixel) and the rms error."""
        s = microstructure_surface(shape, px, seed, kind, angle_deg=tilt) if surface is None else surface
        w = sample_world(s, pixel_size_nm=px, loop=LoopParams(Ki=ki), scan_seed=seed)
        ctl.reset(w.header)
        last, acts, recs = None, [], []
        for k in range(w.header.n_lines):
            act = ctl.plan(k, last)
            last = w.step(act)
            acts.append(act)
            recs.append(last)
        dwell = np.stack([np.ones((2, shape[1])) if a.speed is None else 1 / a.speed for a in acts])
        rate = np.array([a.line_rate_hz for a in acts])
        dwell *= (0.5 / rate)[:, None, None] / dwell.sum(axis=2, keepdims=True)      # as the simulator does it
        e = np.stack([[r.height_trace, r.height_retrace] for r in recs], axis=1) - w.truth["ideal"]
        e -= e.mean(axis=2, keepdims=True)
        return acts, recs, dwell, float(np.sqrt(np.mean(e * e)))

    # (a) limits
    ok, text = True, []
    for name, ctl in (("fixed time, 8 Hz", SpeedPlanner(line_rate_hz=8.0)),
                      ("target 1 nm", SpeedPlanner(target_error_nm=1.0)),
                      ("target 0.01 nm (unreachable)", SpeedPlanner(target_error_nm=0.01)),
                      ("target 100 nm (top speed)", SpeedPlanner(target_error_nm=100.0))):
        acts, _, d, _ = scan(ctl)
        step = float(np.exp(np.abs(np.diff(np.log(d), axis=2)).max()))
        even = max(abs(float((1 / a.speed[0]).sum() / (1 / a.speed[1]).sum()) - 1) for a in acts)
        ok = (ok and d.min() >= ctl.lo * (1 - 1e-6) and d.max() <= ctl.hi * (1 + 1e-6)
              and step <= ctl.ratio * (1 + 1e-6) and even < 1e-6)
        text.append(f"{name}: {1e6 * d.min():.0f}-{1e6 * d.max():.0f} us, {step:.3f}")
    report("a", ok, f"dwell per pixel within {1e6 * ctl.lo:.0f}-{1e6 * ctl.hi:.0f} us, neighbour factor <= {ctl.ratio}, "
                    f"both directions equally long; " + "; ".join(text))

    # (b) line time
    ctl = SpeedPlanner(line_rate_hz=8.0)
    acts, recs, d, _ = scan(ctl)
    dur = np.array([r.line_duration_s for r in recs])
    want = 1 / 8.0 + 2 * 0.005
    report("b", np.abs(dur - want).max() <= 4.1e-5 and d[5:].max() > 2 * d[5:].min(),
           f"fixed-time mode: every line lasts {dur.min():.5f}-{dur.max():.5f} s (wanted {want:.5f} with turnarounds)")

    # (c) determinism, reuse after reset
    again, fresh = scan(ctl), scan(SpeedPlanner(line_rate_hz=8.0))
    report("c", all(np.array_equal(x.speed, y.speed) and x.line_rate_hz == y.line_rate_hz
                    for other in (again, fresh) for x, y in zip(acts, other[0])),
           "same actions bit for bit after reset and from a fresh planner")

    # (d) slows on the edges, both directions, and lowers the error at the same line time
    ok, text = True, []
    for kind in ("lines", "vias", "steps"):
        _, _, d, e_plan = scan(SpeedPlanner(line_rate_hz=8.0), kind)
        _, _, _, e_const = scan(ConstantSpeed(8.0), kind)
        mask = edge_mask(microstructure_surface(shape, px, 3, kind, roughness_nm=0.0, angle_deg=tilt), px)
        r = [float(d[2:, k][mask[2:]].mean() / d[2:, k][~mask[2:]].mean()) for k in (0, 1)]
        ok = ok and min(r) > 1.2 and e_plan < e_const
        text.append(f"{kind} {r[0]:.1f} / {r[1]:.1f}, error {e_const:.2f} -> {e_plan:.2f} nm")
    report("d", ok, "dwell on over off the edge mask (trace / retrace) and error, constant -> planned, at 8 Hz: "
                    + "; ".join(text))

    # (e) target mode: error reached, flat lines finish sooner; gain found from the data
    ctl = SpeedPlanner(target_error_nm=1.0)
    _, _, _, e_t = scan(ctl, "steps")
    s = microstructure_surface(shape, px, 3, "steps", angle_deg=0.0, roughness_nm=0.05)
    s[32:] = s[32:].mean()
    acts = scan(SpeedPlanner(price=3e3), surface=s)[0]
    f1, f2 = (float(np.median([a.line_rate_hz for a in part])) for part in (acts[5:32], acts[40:]))
    report("e", abs(e_t - 1.0) < 0.3 and abs(ctl.ki / 4000 - 1) < 0.15 and f2 > 1.5 * f1,
           f"target 1 nm on steps: true error {e_t:.2f} nm over {shape[0]} lines; gain found {ctl.ki:.0f} 1/s (true "
           f"4000); line rate at one price {f1:.1f} Hz on structured, {f2:.1f} Hz on flat lines")

    # (f) freeze / resume
    ctl = SpeedPlanner(line_rate_hz=8.0)
    ctl.reset(sample_world(np.zeros(shape), pixel_size_nm=px).header)
    a1 = ctl.plan(1, recs[0])
    ctl.freeze()
    a2 = ctl.plan(2, recs[40])
    ctl.resume()
    a3 = ctl.plan(3, recs[40])
    report("f", np.array_equal(a1.speed, a2.speed) and not np.array_equal(a2.speed, a3.speed),
           "plan constant while frozen, adapts again after resume")

    # (g) Nguyen's rule on one step: range kept, slow before the edge in both directions
    d = scan(NguyenRule(), surface=np.where(np.arange(512) < 256, 0.0, 20.0) * np.ones((64, 1)))[2]
    f = 0.5 / d[5] / shape[1]
    report("g", f[0, 100] > 3 * f[0, 255] and f[0, 248] < 0.8 * f[0, 100] and f[1, 263] < 0.8 * f[1, 400],
           f"Nguyen rule on one 20 nm step: {f[0, 100]:.1f} Hz on flat ground, {f[0, 255]:.1f} Hz at the step")

    print(f"self-check took {time.perf_counter() - t_all:.1f} s")
    if fails:
        print(f"FAILED ({', '.join(fails)})")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
