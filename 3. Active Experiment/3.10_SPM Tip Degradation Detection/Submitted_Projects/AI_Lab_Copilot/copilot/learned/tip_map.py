"""Track T: the network's tip as a `contracts.TipMap`, for track A's reconstruction hook and the log.

    from copilot.learned.tip_map import block_estimate
    tip_map = block_estimate(trace, retrace, first, last, split, pixel_size_nm)     # last exclusive
    live = LiveTipMap(); live.reset(header); tip_map = live.step(line_record)           # during a scan; mostly None
    conda run -n microhack python -m copilot.learned.tip_map                          # self-check

CPU, deterministic (`infer.TipEstimator`), weights in copilot/learned/models/t3_doubletip.pt.
`block_estimate` is for lines AFTER a known or alarmed tip change only: its radius falls back to 18 nm where the map
looks nominal (`radius.radius_after_change`). `LiveTipMap` knows of no alarm and never uses the fallback.

The network looks at 128 lines ending at the block's last line, at several column positions. Windows that look nominal
are set aside; of the others PICK chooses. The three rules differ by at most 0.2 nm in pooled radius RMSE
(results/track_t/t3_block_radius.json), so the choice hardly matters.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np

from copilot.contracts import TipMap
from copilot.learned.data import CONTEXT, WIDTH, prepare
from copilot.learned.radius import FALLBACK_NM, UNINFORMED_NM, map_radius

MODEL = Path(__file__).with_name("models") / "t3_doubletip.pt"
HOLD_LINES = 40
PICK = "median"          # "lowest": lowest own error of all windows; "informed": of those that see a change; "median"


@lru_cache(maxsize=1)
def _estimator():
    from copilot.learned.infer import TipEstimator
    return TipEstimator(MODEL)


def window_maps(trace, retrace, line: int, pixel_size_nm: float) -> list[dict]:
    """The network's answer for newest line `line` at columns 0, 256, ... (steps of half a window)."""
    n = np.asarray(trace).shape[1]
    starts = sorted({*range(0, n - WIDTH + 1, WIDTH // 2), n - WIDTH})
    starts += starts[-1:] * (len(starts) % 2)                  # fixed batches of 2 keep the answer repeatable
    out = []
    for a, b in zip(starts[::2], starts[1::2]):
        x = np.stack([prepare(trace, retrace, line, c) for c in (a, b)])
        raw = _estimator().run(x, pixel_size_nm)
        for j, c in enumerate((a, b)):
            lo, hi = np.percentile(x[j], [.1, 99.9])
            out.append({"column": c, "kernel": raw["kernel"][j], "radius": map_radius(raw["kernel"][j], pixel_size_nm),
                        "log_err": float(raw["log_err"][j]), "probs": raw["cls"][j], "depth": max(float(hi - lo), .1)})
    return list({w["column"]: w for w in out}.values())


def choose(windows: list[dict], pick: str = PICK) -> dict:
    informed = [w for w in windows if w["radius"] >= UNINFORMED_NM]
    if pick == "lowest" or not informed:
        return min(windows, key=lambda w: w["log_err"])
    if pick == "informed":
        return min(informed, key=lambda w: w["log_err"])
    return sorted(informed, key=lambda w: w["radius"])[(len(informed) - 1) // 2]


def to_tip_map(w: dict, line: int, pixel_size_nm: float, *, fallback: bool = True, source: str = "t3_doubletip") -> TipMap:
    fallback = fallback and w["radius"] < UNINFORMED_NM
    return TipMap(line=line, first_line=line - CONTEXT + 1, pixel_size_nm=pixel_size_nm, kernel=w["kernel"],
                  valid_depth_nm=w["depth"], radius_nm=FALLBACK_NM if fallback else w["radius"],
                  radius_is_fallback=fallback, class_probs=tuple(w["probs"]),
                  error_nm=max(float(np.exp(w["log_err"])) - .05, 0.0), source=source)


def block_estimate(trace, retrace, first: int, last: int, split: int, pixel_size_nm: float) -> TipMap | None:
    """Tip of the lines first .. last-1 after a change at line `split`; None if the window is wider than the image."""
    if np.asarray(trace).shape[0] < CONTEXT or np.asarray(trace).shape[1] < WIDTH:
        return None
    line = max(last - 1, CONTEXT - 1)
    return to_tip_map(choose(window_maps(trace, retrace, line, pixel_size_nm)), line, pixel_size_nm)


class LiveTipMap:
    """One map every `every` lines from the recorded heights and the pixel size alone, the first after CONTEXT lines.
    Scans narrower than WIDTH columns give no maps. State is the last CONTEXT lines; `reset` starts a new scan.

    hold=True (off by default): after an alarm, the first map with HOLD_LINES lines since the change is held until the next
    alarm, i.e. `step` returns no newer map. The caller reports alarms with `alarm(line)`."""

    def __init__(self, every: int = 16, hold: bool = False):
        self.every, self.hold = int(every), bool(hold)
        self.reset()

    def alarm(self, line: int) -> None:
        self._change, self._held = int(line), False

    def reset(self, header=None) -> None:
        self._trace, self._retrace = deque(maxlen=CONTEXT), deque(maxlen=CONTEXT)
        self._change, self._held = None, False

    def step(self, record) -> TipMap | None:
        self._trace.append(np.array(record.height_trace, np.float64))
        self._retrace.append(np.array(record.height_retrace, np.float64))
        line = int(record.line)
        if len(self._trace) < CONTEXT or self._trace[-1].size < WIDTH or (line - CONTEXT + 1) % self.every:
            return None
        if self._held:
            return None
        self._held = self.hold and self._change is not None and line - self._change >= HOLD_LINES
        px = float(record.pixel_size_nm)
        w = choose(window_maps(np.stack(self._trace), np.stack(self._retrace), CONTEXT - 1, px), "lowest")
        return to_tip_map(w, line, px, fallback=False)


def _self_check() -> None:
    import time
    from copilot.official import datasets
    lab = datasets.label("tune", 1)                                   # blunting on beads
    scan = datasets.generate(lab)
    t, r = (scan[k].astype(np.float64) for k in ("height_trace", "height_retrace"))
    on, px = lab["onset_line"], lab["pixel_size_nm"]
    t0 = time.perf_counter()
    m = block_estimate(t, r, on, on + 128, on, px)
    dt = time.perf_counter() - t0
    again = block_estimate(t, r, on, on + 128, on, px)
    assert np.array_equal(m.kernel, again.kernel) and m.radius_nm == again.radius_nm
    late = t.copy(); late[on + 128:] = 0
    assert np.array_equal(block_estimate(late, r, on, on + 128, on, px).kernel, m.kernel), "later lines were used"
    assert m.eroding_kernel().shape == (81, 145) and block_estimate(t[:, :300], r[:, :300], on, on + 128, on, px) is None
    print(f"ok   repeatable, uses no line after the block, valid TipMap: radius {m.radius_nm:.0f} nm (truth "
          f"{scan['tip_radius_per_line'][on + 127]:.0f}), fallback {m.radius_is_fallback}, first call {dt:.1f} s")
    from copilot.contracts import LineRecord, ScanHeader
    live = LiveTipMap()
    for _ in range(2):                                                # a second scan after reset gives the same maps
        live.reset(ScanHeader("check", 200, 1024, px))
        maps = [live.step(LineRecord(y, px, t[y], r[y])) for y in range(200)]
        lines = [y for y, m in enumerate(maps) if m]
        assert lines == [127, 143, 159, 175, 191] and all(maps[y].line == y and not maps[y].radius_is_fallback for y in lines)
        direct = choose(window_maps(t[:192], r[:192], 191, px), "lowest")
        assert np.array_equal(maps[191].kernel, direct["kernel"])
    held = LiveTipMap(hold=True)
    got = []
    for y in range(200):
        if y == 130:
            held.alarm(130)
        got += [y] if held.step(LineRecord(y, px, t[y], r[y])) else []
    assert got == [127, 143, 159, 175], got                             # 175 is the first with 40 lines since 130
    print(f"ok   LiveTipMap: maps on lines {lines}, the same after reset and as from the whole image")
    print("all checks passed")


if __name__ == "__main__":
    _self_check()
