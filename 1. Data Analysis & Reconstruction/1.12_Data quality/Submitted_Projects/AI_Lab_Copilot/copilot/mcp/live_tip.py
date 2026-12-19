"""The tip shape during a scan, for the live picture and the image with the tip removed. Decides nothing.

    live = LiveShape(); live.reset(header)
    tip_map = live.step(record)              # TipMap or None
    live.alarm(line)                         # the tip alarm: from here on lines of the changed tip are collected

Two sources, both from the recorded heights alone:
- the network of track T (`copilot.learned.tip_map`): every line on a GPU, every 16 lines on the CPU, same weights and the same answer
  up to rounding (self-check). It looks at the last 128 lines and gives nearly round tips.
  Its answer is best soon after a change and gets worse later (track T), so the first map with HOLD_LINES lines since the alarm stays.
- blind reconstruction (`copilot.tip.villarrubia`, Villarrubia 1997) on the lines since the alarm, every BLIND_EVERY lines: every object
  in the image is at least as wide as the tip, so the narrowest shape that all objects allow bounds the tip. It shows lopsided tips, but
  only once enough objects have passed: it takes over when the bound is closed on all sides down to DEPTH_NM[0].

    conda run -n microhack python -m copilot.mcp.live_tip          (self-check, repo root)
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np
from scipy import ndimage

from copilot.contracts import TipMap
from copilot.learned.data import CONTEXT, WIDTH, prepare

__all__ = ["LiveShape", "FreeShape", "BLIND"]

BLIND = "blind reconstruction"           # source of its maps
BLIND_EVERY = 8
DEPTH_NM = (6.0, 10.0)                   # least and largest depth that is claimed; the objects of the demo scene are 8 to 14 nm high
HALF_PX = 44
THRESH_NM = 0.8                          # noise tolerance of the reconstruction
MIN_LINES = 64
HOLD_LINES = 40                          # as in track T's LiveTipMap(hold=True)


class _Network:
    """`window_maps` of track T with all windows of a line in one batch on the GPU."""

    def __init__(self):
        import torch
        from copilot.learned.infer import TipEstimator
        from copilot.learned.tip_map import MODEL

        self.torch = torch
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False      # full float32, as on the CPU
        before = torch.are_deterministic_algorithms_enabled()
        self.net = TipEstimator(MODEL).net.to("cuda")
        torch.use_deterministic_algorithms(before)        # the estimator switches it on for the whole process; CUDA would refuse

    def maps(self, trace, retrace, line: int, px: float) -> list[dict]:
        from copilot.learned.radius import map_radius

        n, torch = trace.shape[1], self.torch
        starts = sorted({*range(0, n - WIDTH + 1, WIDTH // 2), n - WIDTH})
        x = np.stack([prepare(trace, retrace, line, c) for c in starts]).astype(np.float32)
        # PyTorch's fast path for transformer layers gives other numbers on the GPU (1.2 nm in a map, torch 2.15); without it GPU and CPU agree
        fast = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            return self._maps(x, starts, px, map_radius)
        finally:
            torch.backends.mha.set_fastpath_enabled(fast)

    def _maps(self, x, starts, px, map_radius) -> list[dict]:
        torch = self.torch
        with torch.inference_mode():
            out = self.net(torch.from_numpy(x).to("cuda"), torch.full((len(x),), float(px), device="cuda"))
            kernel, log_err, cls = (v.float().cpu().numpy() for v in (out["kernel"], out["log_err"], torch.softmax(out["cls"], 1)))
        made = []
        for j, c in enumerate(starts):
            lo, hi = np.percentile(x[j], [.1, 99.9])
            made.append({"column": c, "kernel": kernel[j], "radius": map_radius(kernel[j], px), "log_err": float(log_err[j]), "probs": cls[j],
                         "depth": max(float(hi - lo), .1)})
        return made


class LiveShape:
    def __init__(self, device: str | None = None, every: int | None = None):
        """device: "cuda", "cpu" or None (GPU if there is one). every: lines between maps of the network (default 1 on the GPU, 16 on the CPU)."""
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.every = every or (1 if self.device == "cuda" else 16)
        self.name = f"height map by our neural network ({'GPU' if self.device == 'cuda' else 'CPU'})"
        self._net = _Network() if self.device == "cuda" else None
        self.reset()

    def reset(self, header=None) -> None:
        self._trace, self._retrace = deque(maxlen=CONTEXT), deque(maxlen=CONTEXT)
        self._since: list | None = None
        self._first, self._blind = 0, False

    def alarm(self, line: int) -> None:
        if self._since is None:                           # the line of the alarm is never before the change
            self._since, self._first = [], int(line)

    def step(self, record) -> TipMap | None:
        t, r = (np.array(z, np.float64) for z in (record.height_trace, record.height_retrace))
        self._trace.append(t)
        self._retrace.append(r)
        line, px = int(record.line), float(record.pixel_size_nm)
        if self._since is not None and line >= self._first:
            z = 0.5 * (t + r)
            self._since.append(z - np.median(z))
            n = len(self._since)
            if n >= MIN_LINES and n % BLIND_EVERY == 0:
                found = self._reconstruct(line, px)
                if found is not None:
                    self._blind = True
                    return found
        if self._since is not None and line > self._first + HOLD_LINES:
            return None
        if self._blind or len(self._trace) < CONTEXT or t.size < WIDTH or (line - CONTEXT + 1) % self.every:
            return None
        from copilot.learned.tip_map import choose, to_tip_map, window_maps
        find = window_maps if self._net is None else self._net.maps
        return to_tip_map(choose(find(np.stack(self._trace), np.stack(self._retrace), CONTEXT - 1, px), "lowest"), line, px, fallback=False)

    def _reconstruct(self, line: int, px: float) -> TipMap | None:
        from copilot.tip.villarrubia import estimate_tip

        k, _ = estimate_tip(np.array(self._since), 2 * HALF_PX + 1, THRESH_NM, height_step=0.01)
        edge = max(k[0].max(), k[-1].max(), k[:, 0].max(), k[:, -1].max())
        if edge > -DEPTH_NM[0]:                            # open on one side: the objects so far do not bound the tip there
            return None
        depth = min(-float(edge), DEPTH_NM[1])
        parts, _ = ndimage.label(k >= -depth)             # places the objects have not bounded yet, apart from the tip: no part of it
        k = np.where((parts == parts[HALF_PX, HALF_PX]) | (k < -depth), np.minimum(k, 0.0), -2 * DEPTH_NM[1])
        return TipMap(line=line, first_line=self._first, pixel_size_nm=px, kernel=k.astype(np.float32), valid_depth_nm=depth, source=BLIND)


class FreeShape:
    """Track T's network for free tip shapes (`copilot.learned.free_shape`) alone, without the reconstruction; every line on a GPU, every 16 on the CPU.
    After the tip alarm the maps carry no radius: the viewer then shows how wide the shape is, as for a reconstruction. Used only if it
    has passed `results/track_b/tip_gate.py`."""

    def __init__(self, device: str | None = None, checkpoint=None, every: int | None = None):
        import torch
        from copilot.learned.free_shape import LiveFreeShape

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.name = f"free shape by our neural network ({'GPU' if self.device == 'cuda' else 'CPU'})"
        self.live = LiveFreeShape(checkpoint, every=every or (1 if self.device == "cuda" else 16), device=self.device)
        self.reset()

    def reset(self, header=None) -> None:
        self.live.reset(header)
        self._changed = False

    def alarm(self, line: int) -> None:
        self._changed = True

    def step(self, record) -> TipMap | None:
        m = self.live.step(record)
        return m if m is None or not self._changed else replace(m, radius_nm=None)


# ----------------------------------------------------------------------------------------------------------
def lopsided_tip():
    """A heavily and unevenly worn tip: the apex, now 5 nm round, and beside it a shoulder of 24 by 12 nm radius, 0.6 nm higher up."""
    from copilot import contracts as c

    return c.TipParams(radius_nm=5.0, lobes=(c.Lobe(9.0, 3.0, 0.6, 24.0, 12.0, 18.0),))


def _self_check() -> None:
    import time

    import copilot.official.scoring  # noqa: F401  (BLAS DLL folder on Windows)
    import torch
    from copilot import contracts as c
    from copilot.mcp.real import real_scene
    from copilot.viewer.tip_compare import tip_error_nm

    tip, make = lopsided_tip(), None
    make = real_scene(seed=6, tip_after=tip)(0)
    records = [make.step() for _ in range(512)]
    answers = {}
    for device in ("cpu", *(("cuda",) if torch.cuda.is_available() else ())):
        live, out, ms = LiveShape(device), {}, []
        for rec in records:
            if rec.line == 212:
                live.alarm(212)
            t = time.perf_counter()
            m = live.step(rec)
            if m is not None:
                out[rec.line] = m
                ms.append(1000 * (time.perf_counter() - t))
        answers[device] = out
        blind = [m for m in out.values() if m.source == BLIND]
        depth = 8.0
        errors = [tip_error_nm(m, tip, 1.0, depth) for m in blind]
        first = blind[0].line
        nominal = tip_error_nm(c.NOMINAL_TIP, tip, 1.0, depth)
        print(f"{device}: {len(out)} maps, {np.median(ms):.0f} ms each (median), {np.percentile(ms, 95):.0f} ms (95 %); reconstruction from line {first} on, "
              f"tip error {errors[0]:.2f} -> {errors[-1]:.2f} nm, delivered tip {nominal:.2f}, network before it "
              f"{tip_error_nm([m for m in out.values() if m.source != BLIND][-1], tip, 1.0, depth):.2f}")
        assert errors[-1] < 0.5 * nominal and 270 < first < 400
    if len(answers) == 2:
        both = [k for k in answers["cpu"] if k in answers["cuda"]]
        worst = np.array([np.abs(answers["cpu"][k].kernel - answers["cuda"][k].kernel).max() for k in both])
        print(f"{len(both)} lines answered by both: largest difference of a height {np.array2string(worst, precision=4)} nm")
        assert len(both) == len(answers["cpu"]) and worst.max() < 0.01
    print("all checks passed")


if __name__ == "__main__":
    _self_check()
