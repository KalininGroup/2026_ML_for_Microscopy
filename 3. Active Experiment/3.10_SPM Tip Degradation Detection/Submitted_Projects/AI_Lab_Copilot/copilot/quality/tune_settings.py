"""Optimisation of the scan settings with the quality score as the reward: the same image error in less time.

    from copilot.quality.tune_settings import optimise
    out = optimise(surface, tip, pixel_size_nm=1.0, loop=LoopParams(), line_rate_hz=1.0)
    out["best"]["settings"], out["best"]["s_per_line"], out["tried"]        # every scan of the search, in order

The loop scans one surface again and again, each time with new noise, and sees only what an operator would have: the recorded
scan and its score. It never reads the true surface.
    goal      the fastest scan whose error is not above target_nm. Without a target: the error of the first scan, which uses
              the settings it is given. With the smallest error as the goal every search would end at or near the slowest scan.
    reward    within_error_nm of `quality_score` (estimated from the scan itself) and the time per line:
              cost = log2(time) + W log2(error / target), W = OVER above the target and UNDER below it. UNDER > 0 makes
              a better gain count although it does not save time at once: it is what allows a higher speed in the next step.
    result    the fastest of the tried scans that meets the target and the rule.
    rule      a scan that loses contact in more than MAX_LOST of its pixels is rejected, whatever its error: the score hardly sees
              an oscillating loop and reads too low when the tip flies. The simulator reports the loss; on an instrument it
              would have to be read from the error signal, which is not tested.
    search    one setting at a time, up or down by its step, kept if the cost falls by MIN_GAIN; after a round without gain all steps are halved.

A further setting is one line in PARAMS (or the argument `params`): the name of a `LoopParams` field with its range and step.
`search` alone works with any function settings -> measurement, so it does not depend on the simulator.

Self-check (simulation, seeds of the development), from the repo root: `conda run -n microhack python -m copilot.quality.tune_settings`.
Report on other seeds against the truth: `results/track_q/tune_report.py`.
"""
from __future__ import annotations

import dataclasses
import json
import math
import sys

import numpy as np

from copilot.quality.score import quality_score

__all__ = ["Param", "PARAMS", "MAX_LOST", "search", "simulated_scan", "optimise"]


@dataclasses.dataclass(frozen=True)
class Param:
    low: float
    high: float
    step: float = 1.0                       # first step: octaves if log, else units of the setting
    log: bool = True

    def move(self, value: float, steps: float) -> float:
        new = value * 2.0 ** (steps * self.step) if self.log else value + steps * self.step
        return float(min(max(new, self.low), self.high))


PARAMS = {
    "Ki": Param(500.0, 16000.0),            # reaches beyond the stability limit of the simulated scanner (about 12600)
    "line_rate_hz": Param(0.5, 32.0),
    "Kp": Param(0.0, 0.5, 0.1, log=False),
    "setpoint_nm": Param(1.0, 10.0),        # at most twice the default: the score sees neither force nor tip wear
}
MAX_LOST = 0.01
MIN_GAIN = 0.02                             # a smaller gain in cost (1.4 % in time) is taken for noise
OVER, UNDER = 10.0, 0.3
FINEST = 0.125                              # the search stops when the steps are smaller than this part of the first


def _cost(m: dict, target_nm: float) -> float:
    if m["rejected"]:
        return 1e3 * (1.0 + m["lost"]) if math.isfinite(m["lost"]) else math.inf      # worse than any kept scan; less loss is better
    over = math.log2(m["error_nm"] / target_nm)
    return math.log2(m["s_per_line"]) + (OVER if over > 0 else UNDER) * over


def search(measure, start: dict, *, params: dict | None = None, target_nm: float | None = None, max_scans: int = 60) -> dict:
    """measure(settings, number of the scan) -> {"error_nm", "s_per_line", "lost"}. Returns {"best", "start", "target_nm", "met", "tried"}: met is False if no scan reached
    the target with contact kept, then `best` is only the nearest one and must not be used as a result. Each entry of
    `tried` holds settings, error_nm, s_per_line, lost, rejected, cost and best_so_far (index of the scan that would be chosen at that point)."""
    params = PARAMS if params is None else params
    tried: list[dict] = []
    best = 0

    def run(settings: dict) -> int:
        nonlocal best, target_nm
        m = dict(measure(settings, len(tried)), settings=dict(settings))
        m["rejected"] = not (math.isfinite(m["error_nm"]) and m["error_nm"] > 0 and m["lost"] <= MAX_LOST)
        if target_nm is None:
            if m["rejected"]:
                raise ValueError("the first scan loses contact or has no error value: give other start settings or a target_nm")
            target_nm = m["error_nm"]
        m["cost"] = _cost(m, target_nm)
        tried.append(m)
        if m["cost"] < tried[best]["cost"] - MIN_GAIN:
            best = len(tried) - 1
        met = [i for i, x in enumerate(tried) if not x["rejected"] and x["error_nm"] <= target_nm]
        m["best_so_far"] = min(met, key=lambda i: (tried[i]["s_per_line"], tried[i]["error_nm"])) if met else best
        return len(tried) - 1

    run(start)
    size, seen = 1.0, {tuple(start.values())}
    while size >= FINEST and len(tried) < max_scans:
        before = best
        for name, p in params.items():
            for sign in (1, -1):
                gained = False
                while len(tried) < max_scans:                        # go on in a direction as long as it pays
                    here = tried[best]["settings"]
                    new = dict(here, **{name: p.move(here[name], sign * size)})
                    key = tuple(round(v, 9) for v in new.values())
                    if new[name] == here[name] or key in seen:
                        break
                    seen.add(key)
                    if run(new) != best:
                        break
                    gained = True
                if gained:
                    break
        if best == before:
            size /= 2
    pick = tried[tried[-1]["best_so_far"]]
    return {"best": pick, "start": tried[0], "target_nm": target_nm, "met": not pick["rejected"] and pick["error_nm"] <= target_nm, "tried": tried}


def simulated_scan(ideal, settings: dict, *, pixel_size_nm: float, loop, noise=None, scan_seed=0) -> dict:
    """One scan of the contact image `ideal` (surface dilated by the tip) with these settings."""
    from copilot.sim.afm_sim import scan_image

    rest = {k: v for k, v in settings.items() if k != "line_rate_hz"}
    return scan_image(ideal, pixel_size_nm=pixel_size_nm, line_rate_hz=settings["line_rate_hz"], loop=dataclasses.replace(loop, **rest),
                      noise=noise, scan_seed=scan_seed)


def lost_fraction(scan: dict) -> float:
    return float(np.mean([scan["lost_trace"], scan["lost_retrace"]]))


def optimise(surface, tip, *, pixel_size_nm: float, loop, line_rate_hz: float, noise=None, params: dict | None = None,
             target_nm: float | None = None, max_scans: int = 60, seed: int = 0) -> dict:
    """Surface (nm) and tip in, best setting and all tried settings out (see `search`). loop, line_rate_hz: the settings to start from."""
    from copilot.sim.dilate import dilate_tips

    params = PARAMS if params is None else params
    ideal = dilate_tips(np.asarray(surface, dtype=float), tip, pixel_size_nm)

    def measure(settings: dict, number: int) -> dict:
        s = simulated_scan(ideal, settings, pixel_size_nm=pixel_size_nm, loop=loop, noise=noise, scan_seed=(seed, number))
        q = quality_score(s["height_trace"], s["height_retrace"], s["error_trace"], s["error_retrace"], pixel_size_nm=pixel_size_nm)
        return {"error_nm": float(q["within_error_nm"]), "s_per_line": 1.0 / settings["line_rate_hz"] + 2 * TURNAROUND_S, "lost": lost_fraction(s)}

    start = {k: float(line_rate_hz if k == "line_rate_hz" else getattr(loop, k)) for k in params}
    start.setdefault("line_rate_hz", float(line_rate_hz))
    return search(measure, start, params=params, target_nm=target_nm, max_scans=max_scans)


TURNAROUND_S = 0.005                        # default of `afm_sim`: waiting time at each end of a line


# ----------------------------------------------------------------------------------------------------------
# sample types and self-check
# ----------------------------------------------------------------------------------------------------------
SAMPLES = ("silicon", "microstructure", "spikes")


def sample(kind: str, seed: int, n: int = 400) -> dict:
    """surface and the keyword arguments of `optimise`, with the settings each generator is used with elsewhere in this repo."""
    from copilot.contracts import TipParams
    from copilot.samples.silicon import SILICON_LOOP, SILICON_NOISE, silicon_surface
    from copilot.sim.afm_sim import LoopParams

    if kind == "silicon":
        return dict(surface=silicon_surface((n, n), 2.0, seed), tip=TipParams(radius_nm=10.0), pixel_size_nm=2.0, loop=SILICON_LOOP,
                    line_rate_hz=2.0, noise=SILICON_NOISE)
    if kind == "microstructure":
        from copilot.samples.microstructure import microstructure_surface
        return dict(surface=microstructure_surface((n, n), 2.0, seed, "mixed"), tip=TipParams(radius_nm=10.0), pixel_size_nm=2.0,
                    loop=LoopParams(), line_rate_hz=1.0)
    from copilot.mcp.real import spike_surface
    return dict(surface=spike_surface((n, n), 1.0, seed, 1), tip=TipParams(radius_nm=2.0), pixel_size_nm=1.0, loop=LoopParams(),
                line_rate_hz=3.0)


def _self_check() -> int:
    ok = True

    def report(name: str, good: bool, text: str) -> None:
        nonlocal ok
        ok &= bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)

    def bowl(s, _):                                          # known answer: error = speed^0.5 (1 + log2(Ki / 4000)^2) / 2, best Ki 4000, 4 Hz
        e = 0.5 * s["line_rate_hz"] ** 0.5 * (1 + math.log2(s["Ki"] / 4000.0) ** 2)
        return {"error_nm": e, "s_per_line": 1 / s["line_rate_hz"], "lost": 0.5 if s["Ki"] > 9000 else 0.0}
    b = search(bowl, {"Ki": 1500.0, "line_rate_hz": 1.0}, params={k: PARAMS[k] for k in ("Ki", "line_rate_hz")}, target_nm=1.0)["best"]
    report("known answer", abs(math.log2(b["settings"]["Ki"] / 4000)) < 0.2 and 3.5 < b["settings"]["line_rate_hz"] < 4.001, f"{b['settings']}")
    for kind in SAMPLES:
        out = optimise(**sample(kind, 1), seed=1)
        json.dumps(out)
        a, b = out["start"], out["best"]
        report(kind, out["met"] and b["error_nm"] <= out["target_nm"] and b["s_per_line"] <= a["s_per_line"] and not b["rejected"],
               f"{a['settings']} -> {b['settings']}, {a['s_per_line'] / b['s_per_line']:.1f} times faster, error {a['error_nm']:.3f} -> "
               f"{b['error_nm']:.3f} nm, {len(out['tried'])} scans, {sum(m['rejected'] for m in out['tried'])} rejected")
    two = {k: PARAMS[k] for k in ("Ki", "line_rate_hz")}
    out = optimise(**sample("silicon", 1), seed=1, params=two)
    report("two settings only", set(out["best"]["settings"]) == set(two) and out["met"], f"{out['best']['settings']}, {len(out['tried'])} scans")
    poor = dict(sample("spikes", 1), line_rate_hz=24.0)
    poor["loop"] = dataclasses.replace(poor["loop"], Ki=1000.0)
    out = optimise(**poor, seed=1, target_nm=0.2)
    report("start that loses contact", out["start"]["rejected"] and out["met"], f"{out['best']['settings']}, {len(out['tried'])} scans")
    out = optimise(**sample("silicon", 1), seed=1, target_nm=0.001, max_scans=10)
    report("goal out of reach", not out["met"], "met is False")
    print("all checks passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_self_check())
