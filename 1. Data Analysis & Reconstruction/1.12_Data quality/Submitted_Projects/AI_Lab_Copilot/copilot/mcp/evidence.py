"""Evidence before spending a tip: scan a few early lines again with the tip of now and compare them with the first time.

    result = rescan(world, records, event_line, n_lines=48)      # dict for the log and the agent; ValueError: not possible

    conda run --no-capture-output -n microhack python -m copilot.mcp.evidence          (self-check, repo root)

The surface under those lines is the same, so what differs comes from the tip. The lines are taken from the start of the
scan, well before the tip event: an event can be raised many lines late, and lines between the change and the event would
compare the changed tip with itself.

Three explanations are tried, each computed from the old lines alone (o = old image):
- as before: o
- wider: o dilated by a ball of radius R. For a round tip that grew from r to r + R this is exact.
- doubled: the same, or o shifted by (dx, dy) and lowered by a height difference, whichever is higher.
The simplest one that explains the new lines wins. If none does, the verdict is "changed otherwise" (debris, for example);
"unclear" means that the lines hold nothing to judge by. Used are the recorded heights
(mean of both directions, median of each line removed) and nothing else.

`RescanWorld` gives the simulated world a `rescan`; only it knows the true surface and tips, and hands out lines only.

Measured (`results/evidence/rescan_bench.py`, demo scene, 48 lines, 7 to 8 objects, rescan at line 240): 100 of 100 right on seeds
not used for setting the thresholds; 20 each of unchanged, 15 nm, 3 to 30 nm, double tip, debris.
Limits
- Objects that stand out are needed; a flat stretch gives "unclear". Other samples than the demo scene were not tried.
- Sideways drift between the two scans is not corrected. The simulator has none. A shift of one pixel already turns "as
  before" into "changed otherwise" (10 of 10) and most "doubled" too (6 of 10): an instrument needs an alignment first.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, signal

from copilot import contracts as c

__all__ = ["rescan", "compare", "RescanWorld", "N_LINES"]

N_LINES = (16, 96)                       # limits of the command
GUARD = 24                               # lines kept free on either side: a second tip reaches this far across
MARGIN = GUARD + 32                      # and before the event: it can be raised this many lines after the change
REACH_NM = 45.0                          # longest shift looked for
MIN_SHIFT_NM = 4.0
SAME = 0.04                              # mean difference on the objects, as part of their height: as before
GAIN = 0.6                               # a richer explanation must bring the rest below this part of the simpler one's
EXPLAINED = 0.2                          # and "wider" and "doubled" must leave less than this of the difference unexplained


def _image(records) -> np.ndarray:
    z = np.array([0.5 * (np.asarray(r.height_trace, float) + np.asarray(r.height_retrace, float)) for r in records])
    return z - np.median(z, axis=1, keepdims=True)


def _ball(z, radius_px: float, px: float):
    """z dilated by a ball: what a round tip with a cap larger by that radius would have drawn."""
    n = int(radius_px)
    if n < 1:
        return z
    v, u = np.mgrid[-n:n + 1, -n:n + 1]
    d2 = u * u + v * v
    inside = d2 <= radius_px ** 2
    return ndimage.grey_dilation(z, footprint=inside, mode="nearest",
                                 structure=px * (np.sqrt(np.maximum(radius_px ** 2 - d2, 0)) - radius_px))


def _shifted(z, dy: int, dx: int, fill: float):
    out = np.full_like(z, fill)
    ny, nx = z.shape
    out[max(dy, 0):ny + min(dy, 0), max(dx, 0):nx + min(dx, 0)] = z[max(-dy, 0):ny - max(dy, 0), max(-dx, 0):nx - max(dx, 0)]
    return out


def compare(old, new, first: int, pixel_size_nm: float) -> dict:
    """old: the lines of the first scan, image (nm) from line 0 on; new: the rescanned lines `first`, first + 1, ...
    All lines of `old` must be from before the change."""
    px, stop = float(pixel_size_nm), first + len(new)
    was = old[first:stop]
    noise = 1.4826 * float(np.median(np.abs(was - np.median(was))))
    height = float(np.percentile(was, 99.8))
    nothing = {"verdict": "unclear", "n_objects": 0, "width_ratio": None, "tip_radius_grew_nm": None, "second_tip_nm": None}
    if height < 10 * noise:
        return {**nothing, "text": "No object stands out in these lines, so they say nothing about the tip."}
    ground = max(6 * noise, 0.15 * height)
    labels, n_objects = ndimage.label(was > 0.4 * height)
    where = (was > ground) | (new > ground)

    def rest(model) -> float:
        d = model - new                                   # a blunt tip covers so much of a line that its median rises
        return float(np.abs(d - np.median(d, axis=1, keepdims=True))[where].mean())

    def wider(radius):
        return _ball(old, radius, px)[first:stop]

    def best_radius(make) -> tuple[float, float]:
        tried = {r: rest(make(r)) for r in (0.0, 1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 23.0, 32.0)}
        for step in (2.0, 1.0, 0.5):
            r0 = min(tried, key=lambda r: tried[r])
            for r in (r0 - step, r0 + step):
                if r >= 0 and r not in tried:
                    tried[r] = rest(make(r))
        r0 = min(tried, key=lambda r: tried[r])
        return r0, tried[r0]

    same = rest(was)
    radius, error_wider = best_radius(wider)

    # second image: where do the new lines stand above the old ones, seen from the old objects?
    extra, reach = np.clip(new - was, 0, height), int(REACH_NM / px)
    pad = np.zeros((len(new) + 2 * reach, new.shape[1] + 2 * reach))
    lo, hi = max(0, first - reach), min(len(old), stop + reach)
    pad[lo - first + reach:hi - first + reach, reach:-reach] = np.clip(old[lo:hi], 0, height)
    score = signal.correlate(pad, extra, mode="valid", method="fft")      # [a, b]: the old image moved by reach - a, reach - b
    dy, dx = np.mgrid[reach:-reach - 1:-1, reach:-reach - 1:-1]
    far = np.hypot(dy, dx) * px
    at = np.argmax(np.where((far >= MIN_SHIFT_NM) & (far <= REACH_NM), score, -np.inf))
    gy, gx = int(dy.ravel()[at]), int(dx.ravel()[at])

    def lowered(sy, sx) -> tuple[np.ndarray, float]:
        """The old lines moved by (sy, sx), and how much lower they came out there."""
        moved = _shifted(old, sy, sx, -height)[first:stop]
        tops = (moved > 0.6 * height) & (was < 0.2 * height)      # second images on free ground
        return moved, float(np.median((moved - new)[tops])) if tops.sum() >= 12 else math.nan

    best = (math.inf, 0, 0, 0.0)
    for sy in range(gy - 2, gy + 3):
        for sx in range(gx - 2, gx + 3):
            moved, step = lowered(sy, sx)
            if math.isfinite(step):
                best = min(best, (rest(np.maximum(was, moved - max(step, 0.0))), sy, sx, max(step, 0.0)))
    error_double, radius_double = math.inf, 0.0
    if math.isfinite(best[0]):
        moved = _shifted(old, best[1], best[2], -height)[first:stop] - best[3]
        radius_double, error_double = best_radius(lambda r: np.maximum(wider(r), moved))

    level = new + np.median(wider(radius) - new, axis=1, keepdims=True)
    ratios = []                                           # width of each object at half its height, now against before
    for k in range(1, n_objects + 1):
        spot = np.flatnonzero(labels.ravel() == k)
        peak = spot[np.argmax(was.ravel()[spot])]
        half = 0.5 * was.ravel()[peak]
        areas = []
        for z in (was, level):
            own, _ = ndimage.label(z > half)
            areas.append(int((own == own.ravel()[peak]).sum()) if own.ravel()[peak] else 0)
        if min(areas) > 0:
            ratios.append(math.sqrt(areas[1] / areas[0]))
    ratio = round(float(np.median(ratios)), 2) if ratios else None

    out = {**nothing, "n_objects": int(n_objects), "width_ratio": ratio,
           "rest_nm": {"as before": round(same, 3), "wider": round(error_wider, 3),
                       "doubled": None if math.isinf(error_double) else round(error_double, 3)}}
    if same < SAME * height:
        return {**out, "verdict": "as before", "text": f"The {n_objects} objects came back as before: the tip has not changed in a "
                                                       f"way these lines can show."}
    if error_double < GAIN * error_wider and error_double < EXPLAINED * same:
        second = [round(best[2] * px, 1), round(best[1] * px, 1), round(best[3], 1)]
        return {**out, "verdict": "doubled", "second_tip_nm": second, "tip_radius_grew_nm": round(radius_double * px, 1),
                "text": f"The objects came back doubled: a second image {second[0]:g} nm along and {second[1]:g} nm across the line, "
                        f"{second[2]:g} nm lower."}
    if error_wider < EXPLAINED * same:
        return {**out, "verdict": "wider", "tip_radius_grew_nm": round(radius * px, 1),
                "text": f"The objects came back wider ({ratio:g} times at half height): the tip radius grew by about {radius * px:.0f} nm."}
    return {**out, "verdict": "changed otherwise", "text": "The objects came back changed, but neither a wider nor a second tip explains how; "
                                                               "debris on the tip would look like this."}


def rescan(world, records, event_line: int, n_lines: int = 48) -> dict:
    """Choose the lines, have `world.rescan(first, last)` scan them, compare. records: the lines of this scan so far, from
    line 0 on; event_line: the estimated first changed line, or the line of the event if there is no estimate."""
    if not hasattr(world, "rescan"):
        raise ValueError("this instrument cannot go back to earlier lines")
    if isinstance(n_lines, bool) or not isinstance(n_lines, int) or not N_LINES[0] <= n_lines <= N_LINES[1]:
        raise ValueError(f"n_lines must be a whole number from {N_LINES[0]} to {N_LINES[1]}, got {n_lines!r}")
    usable = min(event_line, len(records)) - GUARD - MARGIN
    if usable < N_LINES[0]:
        raise ValueError(f"too few lines before the tip event at line {event_line}: at least {N_LINES[0] + GUARD + MARGIN} are needed")
    first, n_lines = GUARD, min(n_lines, usable)
    again = world.rescan(first, first + n_lines - 1)
    old = _image(records[:first + n_lines + GUARD])
    return {**compare(old, _image(again), first, records[0].pixel_size_nm), "lines": [first, first + n_lines - 1],
            "seconds": round(sum(r.line_duration_s or 0.0 for r in again), 1)}


class RescanWorld:
    """A `SimWorld` that can go back: `rescan(first, last)` scans those lines again with the tip of the newest line.
    surface, tips (one per line): the truth of the scene; it stays in here."""

    def __init__(self, world, surface, tips):
        self.world, self.header, self._surface, self._tips, self._count = world, world.header, surface, list(tips), 0

    def step(self, action=None):
        return self.world.step(action)

    def rescan(self, first: int, last: int) -> list[c.LineRecord]:
        from copilot.samples.scan import sample_world
        from copilot.sim.world import SimWorld

        h, w = self.header, self.world
        tip = self._tips[max(w.line - 1, 0)]
        lo, hi = max(0, first - 80), min(h.n_lines, last + 81)                     # what the tip can touch from these lines
        ideal = sample_world(self._surface[lo:hi], tip, pixel_size_nm=h.pixel_size_nm).ideal[first - lo:last + 1 - lo]
        self._count += 1
        again = SimWorld(ideal, pixel_size_nm=h.pixel_size_nm, line_rate_hz=w._rate, loop=w.sim.loop, noise=w.sim.noise,
                         scan_seed=(h.scan_seed or 0) + 500_000 * self._count)
        out = []
        while (rec := again.step()) is not None:
            out.append(c.LineRecord(first + rec.line, rec.pixel_size_nm, rec.height_trace, rec.height_retrace, rec.error_trace,
                                    rec.error_retrace, line_duration_s=rec.line_duration_s))
        return out


# ----------------------------------------------------------------------------------------------------------
def scene_result(seed: int, tip: c.TipParams, n_lines: int = 48, lines: int = 240, change: int = 200) -> dict:
    """One demo scene (spikes and pillars) with this tip from line `change` on, rescanned at line `lines`."""
    from copilot.mcp.real import real_scene

    world = real_scene(seed=seed, tip_after=tip, change_line=change)(0)
    records = [world.step() for _ in range(lines)]
    return rescan(world, records, change + 10, n_lines)


def main() -> None:
    from copilot.mcp.real import double_tip

    for seed in (1, 2, 3):
        r = scene_result(seed, c.NOMINAL_TIP)
        assert r["verdict"] == "as before" and r["lines"] == [24, 71] and r["seconds"] > 0, r
        r = scene_result(seed, c.TipParams(radius_nm=15.0))
        assert r["verdict"] == "wider" and abs(r["tip_radius_grew_nm"] - 13.0) < 3 and r["width_ratio"] > 1.2, r
        tip = double_tip(seed)
        r, true = scene_result(seed, tip), tip.lobes[0]
        assert r["verdict"] == "doubled", r
        off = math.hypot(r["second_tip_nm"][0] - true.du_nm, r["second_tip_nm"][1] - true.dv_nm)
        assert off < 1.5 and abs(r["second_tip_nm"][2] - true.recess_nm) < 0.6, (r, true)
        print(f"seed {seed}: as before, wider and doubled told apart; {r['text']}")
    for bad in (lambda: rescan(object(), [], 200), lambda: scene_result(1, c.NOMINAL_TIP, n_lines=8),
                lambda: scene_result(1, c.NOMINAL_TIP, lines=80, change=40)):
        try:
            bad()
        except ValueError as err:
            print(f"refused: {err}")
        else:
            raise AssertionError("should have been refused")
    flat = np.random.default_rng(0).normal(0, 0.1, (96, 64))
    assert compare(flat, flat[24:72], 24, 1.0)["verdict"] == "unclear"
    print("all checks passed")


if __name__ == "__main__":
    main()
