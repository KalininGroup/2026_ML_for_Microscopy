"""Warning "line N does not fit its neighbours". It does not change any grade.

    check = LineCheck()
    check.reset(header)                # ScanHeader; its content is not used, a fresh state per scan
    line = check.step(record)          # LineRecord of line N + 1; returns N if line N does not fit, else None

What is compared. With d = line N minus the mean of lines N - 1 and N + 1, per pass:
    offset  the median of d: the whole line sits too high or too low
    shape   rms of the rest of d that both passes share: part of the line is off (a streak)
A fault counts only as far as the forward and the backward pass show it alike; what only one pass shows is noise and
is in the grade already. Each number is compared with the largest usual value (95 % quantile) of the last WINDOW lines, so the
sample, its roughness and the usual line wander set the scale, and no constant in nm is needed.

A real step or a tip change is no fault: there lines N - 1 and N + 1 differ from each other as much as line N differs from them.
So the scale is at least NEIGHBOURS times half the distance between lines N - 1 and N + 1.

What it cannot do: faults that last two or more lines look like structure; faults smaller than the usual line-to-line change stay
unseen; a real ridge one line wide that runs along the scan direction is flagged. Why this is a warning and not a
grade: lines of a good image differ because the sample does (track Q page, `immerkaer_slow_nm`).

Self-check and measured rates, from the repo root: `conda run -n microhack python -m copilot.quality.line_check`.
"""
from __future__ import annotations

import math
import sys
from collections import deque

import numpy as np

__all__ = ["LineCheck"]

WINDOW = 128          # earlier lines that set the usual size
WARM_UP = 32          # comparisons needed before the first answer
QUANTILE = 0.95
NEIGHBOURS = 2.0
OFFSET_LEVEL = 4.0    # x the scale; chosen on the seeds TUNE of the self-check, where fault-free scans reach 3.3
SHAPE_LEVEL = 1.2     # the same; fault-free scans reach 0.54, unrelated neighbouring lines give 0.87 on any sample
APART = 8             # a flagged line is kept out of the usual sizes unless another was flagged this many lines before


def _shared(a: np.ndarray, b: np.ndarray) -> float:
    """rms of what two passes have in common."""
    return math.sqrt(max(float(np.mean(a * b)), 0.0))


def _numbers(d) -> tuple[float, float]:
    """(offset, shape) of a pair (forward, backward) of line differences."""
    m = [float(np.median(v)) for v in d]
    offset = min(abs(m[0]), abs(m[1])) if m[0] * m[1] > 0 else 0.0
    return offset, _shared(d[0] - m[0], d[1] - m[1])


class LineCheck:
    """Streaming check, one line late; call `reset` before every scan."""

    def __init__(self) -> None:
        self.reset()

    def reset(self, header=None) -> None:
        self._rows: deque = deque(maxlen=3)           # (line number, (forward, backward))
        self._past: deque = deque(maxlen=WINDOW)      # (offset, shape) of earlier lines
        self._last, self._skip = -10 ** 9, False      # last flagged line; leave out the line after it
        self.score = (0.0, 0.0)                       # last line's (offset, shape) over their scale

    def step(self, rec) -> int | None:
        row = tuple(np.asarray(v, dtype=np.float64) for v in (rec.height_trace, rec.height_retrace))
        self.score = (0.0, 0.0)
        if not all(np.isfinite(v).all() for v in row):
            self._rows.clear()                        # an unusable line is reported elsewhere
            return None
        self._rows.append((int(rec.line), row))
        if len(self._rows) < 3 or self._rows[2][0] - self._rows[0][0] != 2:
            return None
        (_, a), (line, b), (_, c) = self._rows
        here = _numbers([y - 0.5 * (x + z) for x, y, z in zip(a, b, c)])
        apart = _numbers([0.5 * (z - x) for x, z in zip(a, c)])
        flagged = False
        if len(self._past) >= WARM_UP:
            usual = np.quantile(np.array(self._past), QUANTILE, axis=0)
            scale = [max(float(u), NEIGHBOURS * n) for u, n in zip(usual, apart)]
            self.score = tuple(h / s if s > 0 else 0.0 for h, s in zip(here, scale))
            flagged = self.score[0] > OFFSET_LEVEL or self.score[1] > SHAPE_LEVEL
        if flagged and line - self._last > APART:     # one fault shows in three comparisons: none of them is usual
            self._past.pop()
            self._skip = True
        elif self._skip:
            self._skip = False
        else:                                         # also many flags in a row: then the scan has changed, learn it
            self._past.append(here)
        if flagged:
            self._last = line
        return line if flagged else None


# ----------------------------------------------------------------------------------------------------------
# self-check
# ----------------------------------------------------------------------------------------------------------
TUNE, TEST = range(1, 13), range(201, 225)
_KINDS = ("silicon", "microstructure", "spikes", "spikes, tip change")


def _scan(kind: str, seed: int):
    from copilot.contracts import TipParams
    from copilot.samples.silicon import SILICON_NOISE, silicon_surface
    from copilot.samples.scan import scan_sample

    shape = (512, 512)
    if kind == "silicon":
        from copilot.sim.afm_sim import LoopParams
        return scan_sample(silicon_surface(shape, 2.0, seed), TipParams(radius_nm=10.0), pixel_size_nm=2.0, line_rate_hz=2.0,
                           loop=LoopParams(Ki=1400.0), noise=SILICON_NOISE, scan_seed=seed)
    if kind == "microstructure":
        from copilot.samples.microstructure import microstructure_surface
        return scan_sample(microstructure_surface(shape, 2.0, seed, "mixed"), TipParams(radius_nm=10.0), pixel_size_nm=2.0,
                           line_rate_hz=1.0, scan_seed=seed)
    from copilot.mcp.real import spike_surface
    after = TipParams(radius_nm=15.0) if "change" in kind else TipParams(radius_nm=2.0)
    return scan_sample(spike_surface(shape, 1.0, seed, 1), [TipParams(radius_nm=2.0)] * 200 + [after] * 312, pixel_size_nm=1.0,
                       line_rate_hz=3.0, scan_seed=seed)


def _flags(T, R) -> list[int]:
    from types import SimpleNamespace
    check = LineCheck()
    out = (check.step(SimpleNamespace(line=y, height_trace=T[y], height_retrace=R[y])) for y in range(len(T)))
    return [v for v in out if v is not None]


def _job(task) -> dict:
    """Flags of one scan as it is, and with one fault added to both recorded passes at eight lines in turn."""
    kind, seed = task
    s = _scan(kind, seed)
    T, R = np.array(s["height_trace"], float), np.array(s["height_retrace"], float)
    base = _flags(T, R)
    rms = float(np.std(T - T.mean(axis=1, keepdims=True)))
    rng = np.random.default_rng([seed, 77])
    lines = np.linspace(60, 480, 8).astype(int) + rng.integers(0, 20, 8)
    found = {}
    for fault in ("offset", "streak"):
        for size in (0.5, 1.0, 2.0):
            A, B = T.copy(), R.copy()
            for y in lines:
                x = slice(None) if fault == "offset" else slice(int(rng.integers(0, 358)), None)
                if fault == "streak":
                    x = slice(x.start, x.start + 154)                       # 30 % of the line
                A[y, x] += size * rms
                B[y, x] += size * rms
            got = _flags(A, B)
            found[fault, size] = (sum(int(y) in got for y in lines), sum(v not in lines for v in got))
    return {"kind": kind, "seed": seed, "base": base, "near_change": [v for v in base if 199 <= v <= 203], "rms": rms,
            "found": found}


def _self_check() -> int:
    from concurrent.futures import ProcessPoolExecutor

    seeds = TUNE if "tune" in sys.argv[1:] else TEST
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(_job, [(k, s) for k in _KINDS for s in seeds]))
    ok = True
    for kind in _KINDS:
        q = [r for r in rows if r["kind"] == kind]
        total = 8 * len(q)
        false = sum(len(r["base"]) for r in q)
        print(f"{kind:19s} {len(q)} scans of 512 lines, structure {np.median([r['rms'] for r in q]):.2f} nm: {false} lines flagged without a "
              f"fault in {sum(bool(r['base']) for r in q)} scans, {sum(len(r['near_change']) for r in q)} of them at lines 199-203; found of "
              f"{total}: " + ", ".join(f"{f} {s:g} x {sum(r['found'][f, s][0] for r in q)}" for f, s in q[0]["found"]), flush=True)
        ok &= false <= 0.1 * len(q)
    print("sizes are multiples of the structure's rms height; a streak covers 30 % of the line")
    n = 200                                                  # exact cases: a step of the surface, and a fault in one pass only
    rng = np.random.default_rng(0)
    T = 0.02 * rng.standard_normal((n, 256)) + 0.1 * np.sin(np.arange(256) / 9.0)
    R = T + 0.005 * rng.standard_normal(T.shape)
    step, single = np.where(np.arange(n)[:, None] >= 120, 5.0, 0.0), np.zeros((n, 1))
    single[150] = 1.0
    lone = np.random.default_rng(1).standard_normal((n, 256))
    cases = {"clean": (T, R, []), "unrelated lines": (lone, lone + 0.1 * R, []), "surface step": (T + step, R + step, []), "one line, both passes": (T + single, R + single, [150]),
             "one line, one pass": (T + single, R, [])}
    for name, (a, b, want) in cases.items():
        got = _flags(a, b)
        ok &= got == want
        print(f"{'ok  ' if got == want else 'FAIL'} {name}: flagged {got}")
    print("all checks passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_self_check())
