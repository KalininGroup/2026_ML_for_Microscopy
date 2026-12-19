"""Two variants of the optimisation loop in `tune_settings`, which stays as it is (its numbers are the reported ones).

    from copilot.quality.tune_variants import optimise_variant
    out = optimise_variant(surface, tip, pixel_size_nm=..., loop=..., line_rate_hz=..., staged=True, contact="signals")

staged     first integral gain and speed alone, then P gain and setpoint from there, with gain and speed free to follow. If the first scan misses the
           goal or loses contact, the speed is halved until a scan meets it, and the search starts there. The result is the
           fastest scan of both stages that meets the goal, so the second stage cannot make it slower than the first.
contact    "simulator": a scan is rejected by the simulator's own record of lost contact, as in `tune_settings`.
           "signals": by `signal_lost`, from the recorded error signal and the known setpoint only, as it would have to be on an instrument; each scan is
           followed by a strip of 100 lines at 8 Hz (13 s) with the same gains.
           "matched": as "signals", with the speed of the strip and the place of the vibration in its spectrum taken from the resonance of the scanner
           (`matched_lost`). Fewer misses on other scanners, and a regular pattern on the sample is no longer taken for a vibration.

Report on unused seeds: `results/track_q/variants_report.py`. Self-check: conda run -n microhack python -m copilot.quality.tune_variants"""
from __future__ import annotations

import dataclasses
import sys

import numpy as np

from copilot.quality import tune_settings as ts
from copilot.quality.score import quality_score

__all__ = ["optimise_variant", "contact_alarm", "strip_alarm", "signal_lost", "matched_rate_hz", "matched_lost"]


FLIGHT = 0.9                                # the recorded error reaches this part of -setpoint: the tip is off the surface during most of the pixel
TAIL_MIN = 2.41                             # 90 % value over median of the second differences: noise (Gaussian) 2.44, edges above, a pure vibration 1.40
PEAK_MAX = 40.0                             # height of a sharp line in the mean spectrum of the scan lines over its surroundings


STRIP = {"lines": 100, "line_rate_hz": 8.0, "tail_min": 2.39, "peak_max": 80.0}      # test strip, see `strip_alarm`


def contact_alarm(error_trace, error_retrace, setpoint_nm: float, *, edge_px: int = 8, tail_min: float = TAIL_MIN, peak_max: float = PEAK_MAX) -> dict:
    """Does the recorded error signal (nm, zero at the setpoint) show that the tip loses the surface in more than 1 % of the scan?

    flight   part of the pixels in which the error sits near -setpoint: long flights, behind steep descents.
    ringing  an unstable loop bounces off the surface many times per pixel. The pixel mean hides the bounces, so there is no pixel near -setpoint, but
             what is left of the vibration has another statistic than noise (`tail`) or stands out as one sharp line in the spectrum (`peak`).
    `lost` is a graded value for `tune_settings.search` (above MAX_LOST = rejected); for ringing it is a rough severity and no measured part of time.
    Blind spot: ringing on slow scans, where the pixel mean erases it (Kp 0.45 on rough silicon at 2 Hz is missed). `strip_alarm` covers most of it.
    The three limits were set on the development seeds 1-4 (2400 simulated scans in contact mode)."""
    from scipy.ndimage import median_filter

    e = np.concatenate([np.asarray(a, dtype=float) for a in (error_trace, error_retrace)])[:, edge_px:-edge_px]
    flight = float(np.mean(e < -FLIGHT * setpoint_nm))
    second = np.abs(np.diff(e, 2, axis=1))
    middle = float(np.median(second))
    tail = float(np.quantile(second, 0.9)) / middle if middle > 0 else np.inf
    power = np.mean(np.abs(np.fft.rfft((e - e.mean(axis=1, keepdims=True)) * np.hanning(e.shape[1]), axis=1)) ** 2, axis=0)
    around = median_filter(power, 41, mode="nearest")
    peak = float(np.max(power[6:] / np.maximum(around[6:], 1e-30)))
    ringing = tail < tail_min or peak > peak_max
    lost = max(flight, 0.0 if not ringing else 0.05 + 0.4 * float(np.clip((2.44 - tail) / 1.04, 0.0, 1.0)))
    return {"lost": lost, "flight": flight, "tail": tail, "peak": peak, "ringing": ringing}


def strip_alarm(scan_strip, settings: dict) -> dict:
    """Ringing depends on the gains and not on the scan speed, so it is looked for where it shows: in a short strip (STRIP["lines"] lines) scanned faster with
    the same gains and setpoint. scan_strip(settings) -> dict with error_trace, error_retrace. Only `ringing` counts here, flights belong to the speed.
    The speed of the strip was chosen on the development seeds for a scanner resonance of 10 kHz and 400 px per line; 16 Hz worked less well."""
    s = scan_strip(dict(settings, line_rate_hz=STRIP["line_rate_hz"]))
    return contact_alarm(s["error_trace"], s["error_retrace"], settings["setpoint_nm"], tail_min=STRIP["tail_min"], peak_max=STRIP["peak_max"])


def signal_lost(scan: dict, scan_strip, settings: dict) -> float:
    """Value for `tune_settings.search` from recorded signals only: the scan itself, and the strip for ringing."""
    a, b = contact_alarm(scan["error_trace"], scan["error_retrace"], settings["setpoint_nm"]), strip_alarm(scan_strip, settings)
    return max(a["lost"], b["lost"] if b["ringing"] else 0.0)


MATCH = {"ratio": 1.8, "band": (0.36, 0.5), "line_min": 10.0, "size_min": 0.1}


def matched_rate_hz(resonance_hz: float, nx: int) -> float:
    """Line rate of the strip at which 1.8 pixels are recorded per period of the resonance (22.5 Hz for 10 kHz and 400 px)."""
    return MATCH["ratio"] * resonance_hz / (2 * nx)


def matched_lost(scan: dict, scan_strip, settings: dict, resonance_hz: float, *, edge_px: int = 8) -> float:
    """Value for `tune_settings.search`, as `signal_lost`, for a scanner of known resonance. Flights are read from the scan itself. Ringing is read from the strip:
    at this speed a vibration at the resonance appears at 0.44 cycles per pixel, far from any structure of the sample. It counts if it stands out there
    (line_min times the median of the band) and is large enough to matter (size_min of the setpoint, rms), or if the second differences have the
    statistic of a vibration. Limits set on seeds 3 and 4 with 90 simulated scanners."""
    nx = np.asarray(scan["error_trace"]).shape[1]
    s = scan_strip(dict(settings, line_rate_hz=matched_rate_hz(resonance_hz, nx)))
    sp = settings["setpoint_nm"]
    flight, b = contact_alarm(scan["error_trace"], scan["error_retrace"], sp)["flight"], contact_alarm(s["error_trace"], s["error_retrace"], sp)
    e = np.concatenate([np.asarray(s[k], dtype=float) for k in ("error_trace", "error_retrace")])[:, edge_px:-edge_px]
    window = np.hanning(e.shape[1])
    power = np.mean(np.abs(np.fft.rfft((e - e.mean(axis=1, keepdims=True)) * window, axis=1)) ** 2, axis=0)
    f = np.arange(power.size) / e.shape[1]
    band = power[(f >= MATCH["band"][0]) & (f <= MATCH["band"][1])]
    size = float(np.sqrt(2 * power[(f >= 0.36) & (f <= 0.48)].sum() / (window ** 2).sum() / e.shape[1])) / sp
    line = float(band.max() / max(float(np.median(band)), 1e-30))
    ringing = b["tail"] < STRIP["tail_min"] or (line > MATCH["line_min"] and size > MATCH["size_min"])
    return max(flight, 0.05 + min(size, 0.4) if ringing else 0.0)


def optimise_variant(surface, tip, *, pixel_size_nm: float, loop, line_rate_hz: float, noise=None, target_nm: float | None = None, max_scans: int = 80,
                     seed: int = 0, staged: bool = True, contact: str = "simulator") -> dict:
    """Same inputs and result as `tune_settings.optimise`; `tried` holds the scans of both stages, each also with `lost_true` (the simulator's
    record, for the report only) and `stage`."""
    from copilot.sim.dilate import dilate_tips

    if contact not in ("simulator", "signals", "matched"):
        raise ValueError("contact must be 'simulator', 'signals' or 'matched'")
    ideal = dilate_tips(np.asarray(surface, dtype=float), tip, pixel_size_nm)
    done, mid = 0, max(0, (ideal.shape[0] - STRIP["lines"]) // 2)

    def strip(settings: dict) -> dict:
        return ts.simulated_scan(ideal[mid:mid + STRIP["lines"]], settings, pixel_size_nm=pixel_size_nm, loop=loop, noise=noise, scan_seed=(seed, 5000 + done))

    def measure(settings: dict, _) -> dict:
        nonlocal done
        s = ts.simulated_scan(ideal, settings, pixel_size_nm=pixel_size_nm, loop=loop, noise=noise, scan_seed=(seed, done))
        done += 1
        q = quality_score(s["height_trace"], s["height_retrace"], s["error_trace"], s["error_retrace"], pixel_size_nm=pixel_size_nm)
        true = ts.lost_fraction(s)
        lost = (true if contact == "simulator" else signal_lost(s, strip, settings) if contact == "signals" else matched_lost(s, strip, settings, loop.f0_hz))
        return {"error_nm": float(q["within_error_nm"]), "s_per_line": 1.0 / settings["line_rate_hz"] + 2 * ts.TURNAROUND_S, "lost": lost, "lost_true": true}

    start = {k: float(line_rate_hz if k == "line_rate_hz" else getattr(loop, k)) for k in ts.PARAMS}
    if not staged:
        return ts.search(measure, start, target_nm=target_nm, max_scans=max_scans)
    first = ts.search(measure, start, params={}, target_nm=target_nm)
    target, tried = first["target_nm"], [dict(m, stage=0) for m in first["tried"]]
    while not first["met"] and start["line_rate_hz"] > ts.PARAMS["line_rate_hz"].low:
        start = dict(start, line_rate_hz=max(start["line_rate_hz"] / 2, ts.PARAMS["line_rate_hz"].low))
        first = ts.search(measure, start, params={}, target_nm=target)
        tried += [dict(m, stage=0) for m in first["tried"]]
    for stage, steps in ((1, {"Ki": 1.0, "line_rate_hz": 1.0}), (2, {"Kp": 1.0, "setpoint_nm": 0.5, "Ki": 0.5, "line_rate_hz": 0.5})):
        params = {k: dataclasses.replace(ts.PARAMS[k], step=ts.PARAMS[k].step * f) for k, f in steps.items()}
        best = _best(tried, target)
        out = ts.search(measure, best["settings"], params=params, target_nm=target, max_scans=max(max_scans - len(tried), 1))
        tried += [dict(m, stage=stage) for m in out["tried"]]
    best = _best(tried, target)
    return {"best": best, "start": tried[0], "target_nm": target, "met": not best["rejected"] and best["error_nm"] <= target, "tried": tried}


def _best(tried: list, target_nm: float) -> dict:
    """The fastest scan that meets the goal, else the one nearest to it."""
    met = [m for m in tried if not m["rejected"] and m["error_nm"] <= target_nm]
    return min(met, key=lambda m: (m["s_per_line"], m["error_nm"])) if met else min(tried, key=lambda m: m["cost"])


def _self_check() -> int:
    ok = True

    def report(name: str, good: bool, text: str) -> None:
        nonlocal ok
        ok &= bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)

    from copilot.sim.dilate import dilate_tips
    for kind, good, flying, ringing in (("silicon", {}, {"setpoint_nm": 0.1, "Ki": 500.0}, {"Ki": 15000.0}),
                                        ("spikes", {}, {"Ki": 500.0, "line_rate_hz": 32.0, "setpoint_nm": 2.0}, {"Ki": 15000.0})):
        given = ts.sample(kind, 1)
        ideal = dilate_tips(given["surface"], given["tip"], given["pixel_size_nm"])
        base = {k: float(given["line_rate_hz"] if k == "line_rate_hz" else getattr(given["loop"], k)) for k in ts.PARAMS}
        for name, change in (("default", good), ("flights", flying), ("ringing", ringing)):
            settings = dict(base, **change)
            s = ts.simulated_scan(ideal, settings, pixel_size_nm=given["pixel_size_nm"], loop=given["loop"], noise=given.get("noise"), scan_seed=1)
            a, true = contact_alarm(s["error_trace"], s["error_retrace"], settings["setpoint_nm"]), ts.lost_fraction(s)
            report(f"{kind}, {name}", (a["lost"] > ts.MAX_LOST) == (true > ts.MAX_LOST) == (name != "default"),
                   f"truly lost {true:.3f}; flight {a['flight']:.3f}, tail {a['tail']:.2f}, peak {a['peak']:.0f}")
    given = ts.sample("silicon", 1)
    ideal = dilate_tips(given["surface"], given["tip"], given["pixel_size_nm"])
    scan = lambda settings, part=slice(None): ts.simulated_scan(ideal[part], settings, pixel_size_nm=given["pixel_size_nm"], loop=given["loop"], noise=given["noise"], scan_seed=2)
    for kp in (0.0, 0.45):
        settings = {"Ki": 1400.0, "line_rate_hz": 2.0, "Kp": kp, "setpoint_nm": 5.0}
        s = scan(settings)
        true, part = ts.lost_fraction(s), lambda x: scan(x, slice(150, 250))                    # noqa: E731
        for name, value in (("strip", signal_lost(s, part, settings)), ("matched strip", matched_lost(s, part, settings, given["loop"].f0_hz))):
            report(f"hidden ringing, Kp {kp}, with {name}", (value > ts.MAX_LOST) == (true > ts.MAX_LOST) == (kp > 0), f"truly lost {true:.3f}, value {value:.3f}")
    for contact in ("simulator", "signals", "matched"):
        out = optimise_variant(**ts.sample("spikes", 1), seed=1, contact=contact)
        one = [m for m in out["tried"] if m["stage"] <= 1 and not m["rejected"] and m["error_nm"] <= out["target_nm"]]
        report(f"two stages, contact from {contact}", out["met"] and out["best"]["s_per_line"] <= min(m["s_per_line"] for m in one) and out["best"]["lost_true"] <= ts.MAX_LOST,
               f"{out['start']['s_per_line'] / out['best']['s_per_line']:.2f} times faster, {len(out['tried'])} scans, {out['best']['settings']}")
    print("all checks passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_self_check())
