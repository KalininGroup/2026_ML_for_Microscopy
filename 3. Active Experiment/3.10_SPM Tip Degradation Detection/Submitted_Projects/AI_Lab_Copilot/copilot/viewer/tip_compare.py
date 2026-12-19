"""What the viewer needs to judge a tip estimate: the error of the tip over the scan, and the scan with the tip removed.

    curve = error_curve(view, read_truth(folder / "truth_000.json"))   # simulation only
    remover = TipRemover(); image = remover.update(view)               # call again as lines arrive

Tip error, in nm: rms height difference of the estimated and the true tip, apex on apex, over the pixels where either of
the two lies less than `depth_nm` below its apex, both cut off at that depth (deeper parts cannot touch this sample).
`nominal` is the same for "the tip is still as delivered": an estimate is worth something where it stays below that line.

The true tip exists in simulations only. It is kept out of the log: estimators, the agent and the scan process never
read it. `truth_000.json` beside `scan_000.jsonl` holds it, for the viewer alone; whatever is drawn from it must say
"true tip known in simulation only".

Tip removal: the highest surface that fits the recorded heights, S(q) = min over recorded pixels p of I(p) - T(p - q),
where T is the tip of the line of p. So lines before and after a tip change are each corrected with their own tip. The
newest lines still lack the lines below them and can become lower as the scan goes on. Noise pulls the result down a
little, because it is a minimum.

Estimates, from the height maps of `TipMap` records if the log has any: a line uses the first map made at or after it, the
newest lines the newest map until the next one comes. Maps do not depend on the tip alarm, so a late alarm does no
harm; but a change between two maps gives up to 15 lines the wrong one of the two tips.
Without maps, the tip of the tracker records: one per stretch between tip events, and none from an event until the tracker
has a new one. Lines without an estimate only limit the surface at their own pixels, so they are shown as recorded.
Lines between a tip change and its event are then corrected with the old tip.

A tip reconstructed from the objects since the change (`copilot.mcp.live_tip`) describes all lines since the alarm, so each of them is
corrected with the newest one.

A second tip found by `copilot.doubletip` (event with source SECOND_TIP) comes before both: from its first doubled line
on, every line is corrected with the newest tip of that check, the lines before it as above.

Self-check: `conda run -n microhack python -m copilot.viewer.tip_compare`
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path

import numba
import numpy as np

from copilot import contracts as c
from copilot.viewer.scan_view import second_tip_event

__all__ = ["Truth", "write_truth", "read_truth", "tip_error_nm", "estimate_at", "error_curve", "TipRemover",
           "image_error_nm"]

BOX = (40, 72)                                            # half sides in px, as in track T's maps


# ----------------------------------------------------------------------------------------------------------
# the true tip, simulation only
# ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Truth:
    """tips: ((first line, TipParams), ...) in order, from line 0. depth_nm: how far down a tip can touch the sample.
    surface: the true surface, nm."""
    tips: tuple
    depth_nm: float
    surface: np.ndarray | None = field(default=None, compare=False)

    def tip(self, line: int) -> c.TipParams:
        return [t for first, t in self.tips if first <= line][-1]


def write_truth(path, tips, surface) -> Truth:
    """tips: one TipParams per line. surface: the true surface; its 0.1 to 99.9 % height range sets the depth."""
    tips = list(tips)
    changes = [(k, t) for k, t in enumerate(tips) if k == 0 or t != tips[k - 1]]
    truth = Truth(tuple(changes), float(np.ptp(np.percentile(surface, [0.1, 99.9]))), np.asarray(surface, np.float32))
    Path(path).write_text(json.dumps({"note": "true tip of a simulated scan, for the viewer only", "depth_nm": truth.depth_nm,
                                      "tips": [{"first_line": k, "tip": c.dumps(_Wrap(t))} for k, t in changes],
                                      "shape": truth.surface.shape,
                                      "surface": base64.b64encode(truth.surface.astype("<f4").tobytes()).decode("ascii")}), "utf-8")
    return truth


def _Wrap(tip):
    return c.TipEvent(line=0, tip_after=tip)              # a record type that carries a TipParams through the log format


def read_truth(path) -> Truth | None:
    path = Path(path)
    if not path.exists():
        return None
    d = json.loads(path.read_text("utf-8"))
    return Truth(tuple((int(t["first_line"]), c.loads(t["tip"]).tip_after) for t in d["tips"]), float(d["depth_nm"]),
                 np.frombuffer(base64.b64decode(d["surface"]), "<f4").reshape(d["shape"]).astype(np.float64))


# ----------------------------------------------------------------------------------------------------------
# tip error
# ----------------------------------------------------------------------------------------------------------
def _kernel(tip, px: float, depth: float) -> tuple[np.ndarray, float]:
    """(kernel on the common box, depth down to which it is known)."""
    if isinstance(tip, c.TipMap):
        if abs(tip.pixel_size_nm - px) > 1e-6 * px:
            raise ValueError("the tip map has another pixel size than the scan")
        out = np.full((2 * BOX[0] + 1, 2 * BOX[1] + 1), -np.inf)
        hy, hx = (n // 2 for n in tip.kernel.shape)
        y, x = min(hy, BOX[0]), min(hx, BOX[1])
        out[BOX[0] - y:BOX[0] + y + 1, BOX[1] - x:BOX[1] + x + 1] = tip.kernel[hy - y:hy + y + 1, hx - x:hx + x + 1]
        return out, min(depth, tip.valid_depth_nm)
    return c.render_tip(tip, px, BOX), depth


def tip_error_nm(estimate, true: c.TipParams, px: float, depth_nm: float) -> float:
    """rms height difference, see the module text. estimate: TipParams or TipMap."""
    a, depth = _kernel(estimate, px, depth_nm)
    b, _ = _kernel(true, px, depth_nm)
    a, b = np.maximum(a, -depth), np.maximum(b, -depth)
    return float(np.sqrt(np.mean((a - b)[(a > -depth) | (b > -depth)] ** 2)))


def estimate_at(view, line: int):
    """The estimate in force after `line`: the newest TipMap, or the tracker's tip if the log has no maps (None from a tip
    event until the tracker has a new tip). After a finding of the second-tip check: its tip. None if there is none yet."""
    if second_tip_event(view, line) is not None:
        return view.tips[min(line, view.lines_done - 1)]
    if view.tip_maps:
        return next((m for m in reversed(view.tip_maps) if m.line <= line), None)
    event = max((e.line for e in view.events if e.line <= line), default=0)
    return next((t for t in reversed(view.tips[event:line + 1]) if t is not None), None)


def error_curve(view, truth: Truth) -> dict:
    """Per line, NaN where there is nothing: `estimate` and `nominal` (tip error in nm); `few_lines`: the estimate is a
    map that still looks at lines from before the last tip event."""
    n, px = view.header.n_lines, view.header.pixel_size_nm
    out = {"estimate": np.full(n, np.nan), "nominal": np.full(n, np.nan), "few_lines": np.zeros(n, bool)}
    cache: dict = {}
    for k in range(view.lines_done):
        true, est = truth.tip(k), estimate_at(view, k)
        for name, tip in (("nominal", view.header.nominal_tip), ("estimate", est)):
            if tip is not None:
                key = (id(tip) if isinstance(tip, c.TipMap) else tip, true)
                if key not in cache:
                    cache[key] = tip_error_nm(tip, true, px, truth.depth_nm)
                out[name][k] = cache[key]
        if isinstance(est, c.TipMap):
            out["few_lines"][k] = any(est.first_line < e.line <= est.line for e in view.events)
    return out


# ----------------------------------------------------------------------------------------------------------
# tip removal
# ----------------------------------------------------------------------------------------------------------
@numba.njit(parallel=True, cache=True)
def _limit(image, first, last, dy, dx, t, out):
    """out[q] = min(out[q], image[q + u] - T(u)) for the recorded rows first..last-1 only."""
    ny, nx = image.shape
    reach = np.max(np.abs(dy))
    lo, hi = max(0, first - reach), min(ny, last + reach)
    for y in numba.prange(lo, hi):
        for i in range(t.size):
            p = y + dy[i]
            if p < first or p >= last:
                continue
            for x in range(max(0, -dx[i]), min(nx, nx - dx[i])):
                v = image[p, x + dx[i]] - t[i]
                if v < out[y, x]:                         # False for a NaN pixel
                    out[y, x] = v


class TipRemover:
    """`update(view)` -> float64 (n_lines, n_px) with the tip removed, NaN in lines not scanned yet. Heights are the trace,
    levelled as in the viewer's image. Only the lines whose tip can still change are computed again."""

    def __init__(self):
        self._scan = None

    def _start(self, view):
        shape = view.height_trace.shape
        self._scan, self._done, self._first, self._tip, self._maps = view.header.scan_id, 0, 0, None, 0
        self._closed, self._open = np.full(shape, np.inf), np.full(shape, np.inf)
        self._second = None                               # first doubled line, once a second tip has been found

    def _add(self, image, first, last, tip, px):
        if last <= first:
            return
        if tip is None:
            np.fmin(self._open[first:last], image[first:last], out=self._open[first:last])
            return
        relief = float(np.ptp(image[np.isfinite(image)]))
        if isinstance(tip, c.TipMap):
            k = tip.eroding_kernel()
        else:
            half = c.tip_half_width_px(tip, px, relief) if relief > 0 else 0
            k = c.render_tip(tip, px, (min(half, BOX[0]), min(half, BOX[1])))
        iy, ix = np.nonzero(k > -max(relief, 1e-9))       # a deeper point of the tip never touches
        _limit(image, first, last, iy - k.shape[0] // 2, ix - k.shape[1] // 2, k[iy, ix], self._open)

    def update(self, view) -> np.ndarray:
        from copilot.viewer.replay import _levelled

        if self._scan != view.header.scan_id or view.lines_done < self._done:
            self._start(view)
        n, px = view.lines_done, view.header.pixel_size_nm
        image = _levelled(view.height_trace)
        if second_tip_event(view) is not None:
            return self._with_second(view, image, n, px)
        if view.tip_maps and view.tip_maps[-1].source == "blind reconstruction":
            return self._with_second(view, image, n, px)
        if view.tip_maps:
            return self._with_maps(view, image, n, px)
        starts = sorted({0, *(e.line for e in view.events if e.line < n)})
        for first, last in zip(starts, starts[1:] + [n]):
            if last <= self._first or (last <= self._done and last != n):
                continue                                  # closed before
            if first > self._first:                       # a tip event: the lines before it are final
                self._closed = np.minimum(self._closed, self._open)
                self._open = np.full_like(self._open, np.inf)
                self._first, self._done, self._tip = first, first, None
            tip = estimate_at(view, last - 1)
            if tip is not self._tip and tip != self._tip:
                self._open[:] = np.inf
                self._done, self._tip = self._first, tip
            self._add(image, max(self._done, self._first), last, tip, px)
            self._done = last
        return self._result(n)

    def _with_maps(self, view, image, n, px):
        if self._maps == 0:                               # the first map also serves all lines before it
            self._closed[:], self._first = np.inf, 0
        for m in view.tip_maps[self._maps:]:
            self._open[:] = np.inf
            self._add(image, self._first, m.line + 1, m, px)
            self._closed = np.minimum(self._closed, self._open)
            self._first = m.line + 1
        self._maps = len(view.tip_maps)
        self._open[:] = np.inf
        self._add(image, self._first, n, view.tip_maps[-1], px)
        self._done = n
        return self._result(n)

    def _with_second(self, view, image, n, px):
        event = second_tip_event(view)
        found = event.onset_line if event is not None else view.tip_maps[-1].first_line
        if self._second is None:                          # the lines before the change once more, without the later ones
            self._second = found
            self._closed[:] = np.inf
            self._open[:] = np.inf
            first = 0
            for m in [m for m in view.tip_maps if m.source != "blind reconstruction"] or [None]:
                last = min(self._second, self._second if m is None else m.line + 1)
                self._add(image, first, last, m or view.tips[max(self._second - 1, 0)], px)
                first = max(first, last)
            self._closed[:], self._open[:] = self._open, np.inf
            self._done, self._tip = self._second, None
        tip = view.tips[n - 1] if event is not None else view.tip_maps[-1]
        if tip is not self._tip and tip != self._tip:
            self._open[:] = np.inf
            self._done, self._tip = self._second, tip
        self._add(image, self._done, n, tip, px)
        self._done = n
        return self._result(n)

    def _result(self, n):
        out = np.minimum(self._closed, self._open)
        out[~np.isfinite(out)] = np.nan
        out[n:] = np.nan
        return out


def image_error_nm(image, surface, first: int, last: int) -> float:
    """rms height error (nm) of the lines first..last-1 against the true surface; each line's own offset does not count."""
    d = np.asarray(image, np.float64)[first:last] - surface[first:last]
    return float(np.sqrt(np.nanmean((d - np.nanmedian(d, axis=1, keepdims=True)) ** 2)))


# ----------------------------------------------------------------------------------------------------------
def _self_check() -> int:
    import tempfile
    import time

    from copilot.mcp.real import spike_surface
    from copilot.samples.scan import sample_world
    from copilot.sim.afm_sim import NOISE_OFF
    from copilot.viewer.scan_view import ScanView

    n, px, change, seen = 160, 1.0, 70, 80
    surface = spike_surface((n, n), px, 5, 1)
    fresh = c.NOMINAL_TIP
    double = c.TipParams(radius_nm=4.0, lobes=(c.Lobe(12.0, -7.0, 1.0, 3.0, kind="apex"),))
    tips = [fresh] * change + [double] * (n - change)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "truth_000.json"
        made = write_truth(path, tips, surface)
        truth = read_truth(path)
        assert truth == made and truth.tips == ((0, fresh), (change, double)) and read_truth(Path(tmp) / "no.json") is None
    print(f"ok   truth file reads back equal; depth {truth.depth_nm:.1f} nm")

    as_map = lambda tip, line, first=0: c.TipMap(line, first, px, c.render_tip(tip, px, BOX), 25.0)
    round_ = c.TipParams(radius_nm=4.0)
    err = lambda a, b: tip_error_nm(a, b, px, truth.depth_nm)
    mirrored = c.TipParams(radius_nm=4.0, lobes=(c.Lobe(-12.0, 7.0, 1.0, 3.0, kind="apex"),))
    assert err(double, double) == 0 and err(as_map(double, 9), double) < 1e-5 and abs(err(fresh, double) - err(double, fresh)) < 1e-12
    assert err(fresh, double) > 1 and err(round_, double) > 1 and err(mirrored, double) > err(round_, double)
    print(f"ok   tip error: 0 for the true tip, nominal {err(fresh, double):.2f} nm, round tip of the right radius "
          f"{err(round_, double):.2f} nm, second apex on the wrong side {err(mirrored, double):.2f} nm")

    assert np.array_equal(truth.surface, surface.astype(np.float32))
    # a scan without noise; the event comes 10 lines late; once with maps every 16 lines, once with the tracker's tip only,
    # new 16 lines after the event
    world = sample_world(surface, tips, pixel_size_nm=px, line_rate_hz=0.5, noise=NOISE_OFF)
    recs = [world.step() for _ in range(n)]

    def grow(with_maps, after=double):
        view, remover, steps, slow = ScanView(), TipRemover(), [], 0.0
        view.update([world.header])
        for k, rec in enumerate(recs):
            known = None if with_maps or seen <= k < seen + 16 else fresh if k < seen else after
            events = (c.TipEvent(line=k, kind="double_tip"),) if k == seen else ()
            view.update([rec, c.TrackerRecord(line=k, p_event=float(k >= seen), events=events, tip=known)])
            if with_maps and k % 16 == 15:
                view.update([as_map(fresh if k < change else after, k, first=max(0, k - 40))])
            t0 = time.perf_counter()
            steps.append(remover.update(view))
            slow = max(slow, time.perf_counter() - t0) if k > 20 else 0.0
        return view, steps, slow

    mapped, steps_m, slow = grow(True)
    tracked, steps_t, _ = grow(False)
    e, few = (error_curve(mapped, truth)[k] for k in ("estimate", "few_lines"))
    assert np.isnan(e[:15]).all() and np.all(e[15:change] < 1e-5) and np.all(e[change:79] > 1) and np.all(e[79:] < 1e-5)
    assert few[95:127].all() and not few[:95].any() and not few[127:].any()
    curve = error_curve(tracked, truth)
    e = curve["estimate"]
    assert np.all(e[:change] == 0) and np.all(e[change:seen] > 1) and np.isnan(e[seen:seen + 16]).all() and np.all(e[seen + 16:] == 0)
    assert np.all(curve["nominal"][:change] == 0) and np.all(curve["nominal"][change:] > 1)
    print("ok   error curve: maps hold until the next one and do not wait for the alarm; the tracker's tip ends at a tip event; no "
          "value without an estimate; maps with few lines since the event marked")

    from copilot.viewer.replay import _levelled
    image = _levelled(mapped.height_trace)
    after_change = (seen + 20, n - 20)
    err_of = lambda z: image_error_nm(z[:, 20:-20], surface[:, 20:-20], *after_change)
    before, got = err_of(image), {}
    for name, view, steps in (("maps", mapped, steps_m), ("tracker", tracked, steps_t)):
        whole = TipRemover().update(view)
        assert np.allclose(steps[-1], whole, atol=1e-9), name
        assert np.isnan(steps[40][41:]).all() and np.isfinite(steps[40][:41]).all() and np.nanmax(whole - image) < 1e-9
        got[name] = err_of(whole)
        assert got[name] < 0.7 * before, (name, got, before)
    wrong = err_of(grow(True, mirrored)[1][-1])
    assert got["maps"] < 0.7 * wrong
    print(f"ok   tip removal, line by line == all at once, never above the recorded image; rms error against the true surface after "
          f"the change: recorded {before:.2f} nm, maps removed {got['maps']:.2f}, tracker's tip removed {got['tracker']:.2f}, mirrored tip "
          f"{wrong:.2f}; slowest update {1e3 * slow:.0f} ms")
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
