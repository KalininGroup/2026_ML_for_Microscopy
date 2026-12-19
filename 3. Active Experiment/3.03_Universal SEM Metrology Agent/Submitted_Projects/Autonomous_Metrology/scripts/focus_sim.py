"""Locate's focus search on REAL score curves: old autofocus (start +-1 mm, 5 + 3 + 3) against focus.bracket_search.

Reads every locate focus sweep in the recorded live traces (align focus_step events up to the first align autofocus
after the stage map), fits s(f) = A / sqrt(1 + ((f - f0) / w)^2) to each (the 1/blur shape _peak assumes), and runs
both searches against that curve with the frame-to-frame scatter of real scores (log sd SIGMA) and a noise floor
set by the sweep's best significance. Error = |found - f0|. Offline; reads only the trace files.

    uv run python scripts/focus_sim.py /path/to/runs/live-traces/live-2026-12-17
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from microscopy import challenges, config
from microscopy.align.focus import _peak, bracket_search

SIGMA = 0.45  # log sd of one frame's score about the fitted curve (fit residuals 0.3-0.6 on real sweeps)
TRIALS = 300


def sweeps(root: Path) -> list[dict]:
    starts = {cid: challenges.snapshot()[cid]["start"]["controls"] for cid in challenges.challenge_ids()}
    out, seen = [], set()
    for tr in sorted(root.glob("*/*/trace.jsonl")):
        cid = next((c for c in starts if c in tr.parent.name), None)
        steps, mapped = [], False
        for line in tr.open():
            e = json.loads(line)
            if (e["module"], e["action"]) == ("locate", "overview"):
                mapped = True
            elif mapped and (e["module"], e["action"]) == ("align", "focus_step"):
                steps.append((e["params"]["focus"], e["params"]["score"], e["params"]["significance"]))
            elif mapped and (e["module"], e["action"]) == ("align", "autofocus"):
                break
        key = tuple(round(s) for _, s, _ in steps)
        if cid is None or len(steps) < 5 or key in seen:  # sandbox copies of one sweep count once
            continue
        seen.add(key)
        f, s, z = (np.array(v, float) for v in zip(*steps, strict=True))
        out.append({"name": tr.parent.name, "wd": starts[cid]["wd"], "start": starts[cid]["focus"], "f": f, "s": s,
                    "z": z, "p": fit(f, s)})
    return out


def model(p, f):
    a, f0, w = p
    return a / np.sqrt(1 + ((f - f0) / w) ** 2)


def fit(f: np.ndarray, s: np.ndarray) -> tuple[float, float, float]:
    floor = 0.02 * s.max()
    best = None
    for w0 in (50e-6, 100e-6, 200e-6, 400e-6):
        r = least_squares(lambda p: np.log(np.maximum(model(p, f), floor)) - np.log(np.maximum(s, floor)),
                          [s.max(), f[np.argmax(s)], w0], x_scale=[s.max(), 1e-4, 1e-4],
                          bounds=([0, f.min() - 2e-3, 5e-6], [np.inf, f.max() + 2e-3, 3e-3]))
        best = r if best is None or r.cost < best.cost else best
    return tuple(best.x)


def simulated(p, noise: float, rng: np.random.Generator):
    """A `look` on the fitted curve with real-sized scatter, and its image counter."""
    count = [0]

    def look(f: float) -> tuple[float, float]:
        count[0] += 1
        s = model(p, f) * np.exp(rng.normal(0, SIGMA)) + rng.normal(0, noise)
        return s, s / noise

    return look, count


def old_search(look, start: float) -> float | None:
    """align.autofocus(inst) as it was: start +-1 mm in 5, then 2 rounds of 3, each 4x finer."""
    tried, scores, sure, centre, half = [], [], -np.inf, start, 1e-3
    for round_ in range(3):
        fs = list(np.linspace(centre - half, centre + half, 5 if round_ == 0 else 3))
        for f in fs:
            s, z = look(f)
            tried.append(f)
            scores.append(s)
            sure = max(sure, z)
        if sure < config.FOCUS_MIN_SIGNIFICANCE:
            return None
        centre, half = _peak(tried, scores), (fs[1] - fs[0]) / 4
    return centre


def main(root: Path) -> None:
    warnings.simplefilter("ignore")
    rows = []
    print(f"{'sweep':44} {'f0-wd':>6} | {'old: med p90 images fail':>26} | {'new: med p90 images fail':>26}")
    for sw in sweeps(root):
        a, f0, _ = sw["p"]
        noise = a / max(sw["z"].max(), 1.0)
        line, row = f"{sw['name'][16:60]:44} {(f0 - sw['wd']) * 1e6:+6.0f}", []
        for which in ("old", "new"):
            rng, errs, n = np.random.default_rng(7), [], []
            for _ in range(TRIALS):
                look, count = simulated(sw["p"], noise, rng)
                v = old_search(look, sw["start"]) if which == "old" else \
                    bracket_search(look, sw["wd"] + config.FOCUS_WD_OFFSET_M)
                errs.append(np.inf if v is None else abs(v - f0) * 1e6)
                n.append(count[0])
            e = np.array(errs)
            ok = np.isfinite(e)
            med, p90 = (np.median(e[ok]), np.percentile(e[ok], 90)) if ok.any() else (np.nan, np.nan)
            line += f" | {med:9.0f} {p90:5.0f} {np.mean(n):6.1f} {1 - ok.mean():4.2f}"
            row.append((med, np.mean(n), 1 - ok.mean(), np.mean(e[ok] > 50) if ok.any() else 1.0))
        print(line)
        rows.append(row)
    r = np.array(rows)
    for k, which in enumerate(("old", "new")):
        print(f"{which}: median error {np.nanmedian(r[:, k, 0]):.1f} um, images {r[:, k, 1].mean():.1f}, "
              f"no focus found {r[:, k, 2].mean():.2f}, P(error > 50 um) {r[:, k, 3].mean():.2f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
