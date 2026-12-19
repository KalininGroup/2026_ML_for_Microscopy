"""Demo scan log for the viewer: a simulated scan with one tip change, no Auburn emulator needed.

    from copilot.viewer.demo_log import write_demo_log
    truth = write_demo_log("demo.jsonl")                       # 256 x 256 px, tip changes at line 115
    write_demo_log("live.jsonl", realtime=True, speedup=4)     # lines appear as on the instrument, 4x faster

    conda run -n microhack python -m copilot.viewer --demo     (from the repo root: write one and show it)

A surface with sharp features is imaged with the nominal tip, from `change_line` on with a double tip, and
scanned through `copilot.samples.scan.sample_world` with the default loop and noise. The "estimator" is an
oracle: it reads the truth and writes what a working tracker would write (tip per line, an event
probability that rises a few lines after the change, one tip event, a quality score whose tip part drops,
messages). It only exists to give the viewer a complete log; nothing in it is an estimate.
"""
from __future__ import annotations

import inspect
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from copilot import contracts as c
from copilot.log import LogWriter
from copilot.samples.scan import sample_world

__all__ = ["write_demo_log", "demo_surface", "DOUBLE_TIP"]

DOUBLE_TIP = c.TipParams(lobes=(c.Lobe(du_nm=12.0, dv_nm=-6.0, recess_nm=1.5, radius_a_nm=3.0, kind="apex"),))
_EVENT_DELAY = 3                  # lines between the true change and the oracle's event
_GOAL = 0.7


def _rng(seed, *key: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=key)))


def _fallback_surface(n_lines: int, n_px: int, pixel_size_nm: float, seed) -> np.ndarray:
    """Spikes and flat-topped pillars (8-14 nm high) on 0.15 nm rms roughness, one feature per cell of a
    jittered grid of about 64 nm pitch, so every part of the scan has something that shows the tip."""
    px = float(pixel_size_nm)
    rng = _rng(seed, 1)
    white = rng.standard_normal((n_lines, n_px))
    ky = 2 * np.pi * np.fft.fftfreq(n_lines, d=px)[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(n_px, d=px)[None, :]
    rough = np.fft.irfft2(np.fft.rfft2(white) * np.exp(-(kx * kx + ky * ky) * (6.0 ** 2 / 8.0)), s=(n_lines, n_px))
    rough -= rough.mean()
    surface = rough * (0.15 / max(float(rough.std()), 1e-12))

    rng = _rng(seed, 2)
    x = (np.arange(n_px) * px)[None, :]
    y = (np.arange(n_lines) * px)[:, None]
    cells_y = max(1, int(round(n_lines * px / 64.0)))
    cells_x = max(1, int(round(n_px * px / 64.0)))
    pitch_y, pitch_x = n_lines * px / cells_y, n_px * px / cells_x
    features = np.zeros((n_lines, n_px))
    for iy in range(cells_y):
        for ix in range(cells_x):
            cx = (ix + rng.uniform(0.3, 0.7)) * pitch_x
            cy = (iy + rng.uniform(0.3, 0.7)) * pitch_y
            height = rng.uniform(8.0, 14.0)
            r = np.hypot(x - cx, y - cy)
            if rng.random() < 0.6:                        # spike: a cone much sharper than the tip
                shape = height * np.maximum(1.0 - r / rng.uniform(2.5, 4.0), 0.0)
            else:                                         # pillar: flat top, vertical wall
                shape = height * (r <= rng.uniform(6.0, 11.0))
            np.maximum(features, shape, out=features)
    return surface + features


def demo_surface(n_lines: int, n_px: int, pixel_size_nm: float, seed=0) -> tuple[np.ndarray, str]:
    """True surface (n_lines, n_px) in nm and the name of its generator: "microstructure" when
    `copilot.samples.microstructure.microstructure_surface` exists and accepts a shape, pixel size and seed,
    else the built-in "spikes_pillars"."""
    try:
        from copilot.samples.microstructure import microstructure_surface
    except Exception:                                     # module absent or broken: the demo must still run
        microstructure_surface = None
    if microstructure_surface is not None:
        known = {"shape": (n_lines, n_px), "n_lines": n_lines, "ny": n_lines, "n_px": n_px, "nx": n_px,
                 "pixel_size_nm": float(pixel_size_nm), "seed": seed}
        try:
            params = inspect.signature(microstructure_surface).parameters.values()
            kw = {p.name: known[p.name] for p in params if p.name in known}
            missing = [p.name for p in params if p.name not in known and p.default is p.empty
                       and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
            if not missing:
                out = microstructure_surface(**kw)
                if isinstance(out, dict):
                    out = out.get("surface")
                elif isinstance(out, (tuple, list)):
                    out = out[0]
                out = np.asarray(out, dtype=np.float64)
                if out.shape == (n_lines, n_px) and np.isfinite(out).all() and np.ptp(out) > 1.0:
                    return out, "microstructure"
        except Exception:
            pass
    return _fallback_surface(n_lines, n_px, pixel_size_nm, seed), "spikes_pillars"


def _p_event(line: int, change_line: int, jitter: float) -> float:
    """Oracle event probability: a low floor, then a steep rise that passes 0.8 `_EVENT_DELAY` lines
    after the change."""
    d = line - change_line
    rise = 0.0 if d < 0 else 1.0 / (1.0 + math.exp(-1.6 * (d - (_EVENT_DELAY - 1))))
    return float(min(max(0.02 + jitter + 0.95 * rise, 0.0), 1.0))


def write_demo_log(path, *, n_lines: int = 256, n_px: int = 256, pixel_size_nm: float = 2.0, seed: int = 0,
                   change_line: int | None = None, realtime: bool = False, speedup: float = 1.0,
                   line_rate_hz: float = 2.0, tip_after: c.TipParams = DOUBLE_TIP,
                   on_line: Callable[[int], None] | None = None) -> dict:
    """Write a complete demo scan log to `path` and return the truth.

    change_line: first line scanned with `tip_after` (default: 45 % of the scan). The oracle raises its
        event `_EVENT_DELAY` = 3 lines later, with the true tips as tip_before / tip_after.
    realtime: sleep before each line for its `line_duration_s` divided by `speedup`, so a follower sees
        the log grow as on the instrument (256 lines at 2 Hz: about 2 min at speedup 1).
    on_line: called with the line index after all records of that line are written (tests poll a
        `LogFollower` here).
    Returns {"path", "scan_id", "n_lines", "n_px", "pixel_size_nm", "change_line", "event_line",
    "tip_before", "tip_after", "surface_kind"}; event_line is None if the scan ends before the event.
    """
    if n_lines < 2 or n_px < 2:
        raise ValueError("the demo scan needs at least 2 lines and 2 pixels per line")
    if not speedup > 0:
        raise ValueError("speedup must be positive")
    change = int(round(0.45 * n_lines)) if change_line is None else int(change_line)
    if not 0 < change < n_lines:
        raise ValueError("change_line must lie inside the scan (0 < change_line < n_lines)")
    surface, kind = demo_surface(n_lines, n_px, pixel_size_nm, seed)
    tip_before = c.NOMINAL_TIP
    tips = [tip_before] * change + [tip_after] * (n_lines - change)
    scan_id = f"demo-{seed}"
    world = sample_world(surface, tips, pixel_size_nm=pixel_size_nm, line_rate_hz=line_rate_hz, scan_seed=seed,
                         scan_id=scan_id, meta={"sample": kind, "demo": "oracle estimator, reads the truth"})
    rng = _rng(seed, 3)
    event_kind = "double_tip" if any(lobe.kind == "apex" for lobe in tip_after.lobes) else "unknown"
    k_class = c.CLASSES.index(event_kind) if event_kind in c.CLASSES else c.CLASSES.index("abrupt_fracture")
    event_line = None
    quality_tip = 0.95
    alarm_said = False
    path = Path(path)
    with LogWriter(path, world.header) as log:
        log.write(c.Message(f"scan started: {n_lines} lines x {n_px} px, {pixel_size_nm:g} nm/px, "
                            f"{line_rate_hz:g} lines/s", line=0, source="demo"))
        while True:
            y = world.line
            rec = world.step()
            if rec is None:
                break
            if realtime and rec.line_duration_s:
                time.sleep(rec.line_duration_s / speedup)
            p = _p_event(y, change, float(rng.uniform(0.0, 0.03)))
            events = ()
            if event_line is None and p >= 0.8:
                event_line = y
                events = (c.TipEvent(line=y, onset_line=change, kind=event_kind, confidence=round(p, 3),
                                     tip_before=tip_before, tip_after=tip_after, source="demo oracle"),)
            probs = [0.0] * len(c.CLASSES)
            probs[0], probs[k_class] = 1.0 - p, p
            flat = float(np.ptp(rec.height_trace)) < 1.0
            tracker = c.TrackerRecord(line=y, p_event=p, class_probs=tuple(probs), tip=tips[y],
                                      tip_confidence=0.9, stripe_state="flat" if flat else "informative",
                                      segment=0 if event_line is None else 1, events=events)
            target = 0.95 if event_line is None else 0.55
            quality_tip += 0.5 * (target - quality_tip)   # the tip part settles over a few lines
            general = 0.86 + float(rng.normal(0.0, 0.01))
            alarm = quality_tip < _GOAL
            quality = c.QualityRecord(line=y, general=round(general, 4), tip=round(quality_tip, 4), goal=_GOAL,
                                      alarm=alarm, parts={"tip_radius_nm": tips[y].effective_radius_nm,
                                                          "tip_contacts": 1 + len(tips[y].lobes)})
            for r in (rec, tracker, *events, quality):
                log.write(r)
            if events:
                log.write(c.Message(f"tip event at line {y}: {event_kind.replace('_', ' ')}, first changed "
                                    f"line {change} (confidence {p:.2f})", level="warning", line=y,
                                    source="demo oracle"))
            if alarm and not alarm_said:
                alarm_said = True
                log.write(c.Message(f"tip quality {quality_tip:.2f} is below the goal {_GOAL:.2f}: exchange "
                                    f"the tip or accept a lower goal", level="warning", line=y, source="demo"))
            if on_line is not None:
                on_line(y)
        log.write(c.Message(f"scan complete: {n_lines} lines", line=n_lines - 1, source="demo"))
        log.end(c.ScanEnd(lines_done=n_lines))
    return {"path": str(path), "scan_id": scan_id, "n_lines": n_lines, "n_px": n_px,
            "pixel_size_nm": float(pixel_size_nm), "change_line": change, "event_line": event_line,
            "tip_before": tip_before, "tip_after": tip_after, "surface_kind": kind}
