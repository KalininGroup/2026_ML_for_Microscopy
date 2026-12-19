"""Learned speed planner: a small network predicts the next line's surface; the rule planner's allocation does the rest.

    planner = NetPlanner(weights, target_error_nm=1.0)      # same arguments as SpeedPlanner, plus the weights file

`SpeedPlanner` plans line k from the surface estimate of line k - 1, moved sideways by the shift seen so far
(`speed.py`, step 4). Its stated limits are exactly what a prediction can improve: a feature that starts in line k
is not in line k - 1; edges nearly parallel to the fast axis jump between lines; rough surfaces are only correlated
over a few lines. `NetPlanner` replaces only that prediction (`_predict`). The loop-gain estimate, the price or
target logic, `allocate` with its limits (dwell_min_s, dwell_max_s, max_ratio) and the hindsight guard, which
scores every candidate on the surface actually found, are the rule planner's, unchanged.

Input: the last `N_LINES` recorded lines, `N_CH` channels each (`channels`): the rule's surface estimate, trace and
retrace height + error, both heights, log dwell of both directions. Recorded data only: never the true surface, the
gains or the sample class. Output: the next line's surface minus the last surface estimate.
Training (scratches/s1_data.py, s1_train.py): simulation, target the true contact line; planner and simulator share
the physics. Seeds: training `TRAIN_SEED0` + ..., test `TEST_SEED0` + 1000 * class number + 0..7, drawn on
2026-12-17 before any training, scored once (scratches/s1_score.py).

Result (results/speed_net/s1_test_w1.txt, 8 test seeds per class, 2026-12-17): the network does not pass the rule
fixed beforehand (more time saved than the rule planner on most classes). Over 41 class / gain / reference cells in
target mode it is better in 17, equal in 16, worse in 8, mean +0.2 points; fixed line time +0.3. Consistent gains
only on "mixed" (+1 to +3) and vias (+1); losses on rough silicon at tuned gains (-6 to -7) and trenches at 4 Hz
(-3). Contact loss as the rule's. Reason: on microstructures the rule is within 1 to 3 points of "preview" (the
same allocation shown the true next line), the ceiling of any next-line prediction; on silicon (correlation length
3.7 nm, 2 nm between lines) the next line is largely unpredictable. A second output for the step spread (w2) did not
help on validation. Simulation only; planner and simulator share the physics.

Self-check, from the repo root: `conda run -n microhack python -m copilot.control.speed_net [weights]`.
"""
from __future__ import annotations

import numpy as np

from copilot.control import speed as sp
from copilot.contracts import Action, LineRecord

__all__ = ["NetPlanner", "channels", "dwell_of", "make_net", "net_input", "N_LINES", "N_CH", "SCALE_NM",
           "TRAIN_SEED0", "TEST_SEED0"]

N_LINES = 8                       # recorded lines the network sees
N_CH = 7
SCALE_NM = 5.0                    # heights are divided by this
DWELL_REF_S = 1e-4
TRAIN_SEED0, TEST_SEED0 = 5_000_000, 9_000_000   # 7,000,000-7,099,999 are track B's false-alarm benches


def dwell_of(act: Action, n: int) -> np.ndarray:
    """Dwell (2, n) in seconds that the simulator gives an action (as speed.py's self-check computes it)."""
    d = np.ones((2, n)) if act.speed is None else 1.0 / np.asarray(act.speed, dtype=float)
    return d * (0.5 / act.line_rate_hz) / d.sum(axis=1, keepdims=True)


def channels(rec: LineRecord, dwell: np.ndarray) -> np.ndarray:
    """(N_CH, n) per recorded line, heights in nm as recorded."""
    est, _ = sp.surface_estimate(rec, dwell)
    a = rec.height_trace + rec.error_trace
    b = rec.height_retrace + rec.error_retrace
    return np.stack([est, a, b, rec.height_trace, rec.height_retrace,
                     np.log(dwell[0] / DWELL_REF_S), np.log(dwell[1] / DWELL_REF_S)])


def net_input(hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """hist (N_LINES, N_CH, n), oldest first -> (input (N_LINES * N_CH, n) float32, base surface (n,)).
    Heights relative to the mean of the last surface estimate, in units of SCALE_NM."""
    base = hist[-1, 0].astype(np.float64)
    x = hist.astype(np.float32).copy()
    x[:, :5] = (x[:, :5] - np.float32(base.mean())) / SCALE_NM
    return x.reshape(-1, x.shape[-1]), base


def make_net(width: int = 64, n_out: int = 2):
    """n_out 1: next-surface residual; 2: also log variance of the pixel-to-pixel step around the mean (`NetPlanner`)."""
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.c1 = nn.Conv1d(width, width, 3, padding=d, dilation=d, padding_mode="replicate")
            self.c2 = nn.Conv1d(width, width, 3, padding=1, padding_mode="replicate")
            self.act = nn.GELU()

        def forward(self, x):
            return x + self.c2(self.act(self.c1(self.act(x))))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(N_LINES * N_CH, width, 5, padding=2, padding_mode="replicate")
            self.blocks = nn.Sequential(*[Block(d) for d in (1, 2, 4, 8, 16, 32, 1)])
            self.out = nn.Conv1d(width, n_out, 3, padding=1, padding_mode="replicate")

        def forward(self, x):                              # (B, N_LINES * N_CH, n) -> (B, n_out, n)
            return self.out(self.blocks(self.inp(x)))

    return Net()


class NetPlanner(sp.SpeedPlanner):
    """SpeedPlanner whose next-line prediction comes from the network (module docstring). Until `N_LINES` lines are
    recorded, and right after a freeze, it predicts as the rule does.

    A mean prediction smooths what cannot be foreseen, and the allocation sees only the pixel-to-pixel steps of the
    surface (`_value_kernel` uses h[i] - h[i-1]). With `spread` (two-output weights) the planned surface has the
    predicted step direction and the expected step size sqrt(mean^2 + variance), so unforeseeable roughness still
    gets its time."""

    def __init__(self, weights, spread: bool = True, **kw):
        super().__init__(**kw)
        import torch

        torch.set_num_threads(1)
        state = weights if isinstance(weights, dict) else torch.load(weights, map_location="cpu", weights_only=True)
        self.net = make_net(n_out=state["out.bias"].numel())
        self.spread = spread and state["out.bias"].numel() == 2
        self.net.load_state_dict(state)
        self.net.eval()
        self._torch = torch

    def reset(self, header) -> None:
        super().reset(header)
        self._hist: list[np.ndarray] = []

    def freeze(self) -> None:
        super().freeze()
        self._hist = []

    def plan(self, line: int, last: LineRecord | None) -> Action:
        if last is not None and not self._frozen and last.error_trace is not None and last.error_retrace is not None:
            self._hist = (self._hist + [channels(last, self.dwell)])[-N_LINES:]
        return super().plan(line, last)

    def _predict(self, h):
        if len(self._hist) < N_LINES:
            return super()._predict(h)
        x, base = net_input(np.stack(self._hist))
        with self._torch.no_grad():
            out = self.net(self._torch.from_numpy(x)[None])[0].numpy().astype(np.float64)
        mean = base + SCALE_NM * out[0]
        if not self.spread:
            return mean
        m = np.diff(mean)
        step = np.sign(m) * np.sqrt(m * m + SCALE_NM ** 2 * np.exp(np.clip(out[1, 1:], -30, 10)))
        return np.concatenate([[mean[0]], mean[0] + np.cumsum(step)])


def _self_check(weights=None) -> int:
    import time

    import torch

    from copilot.control import bench

    t0 = time.perf_counter()
    fails = []

    def report(tag, ok, text):
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    # (a) untrained net with a zero output layer predicts the last estimate: planner keeps the limits
    torch.manual_seed(0)
    net = make_net(n_out=1)
    torch.nn.init.zeros_(net.out.weight)
    torch.nn.init.zeros_(net.out.bias)
    smp = bench.make_sample("lines", TRAIN_SEED0, "default", (48, 512))
    ctl = NetPlanner(net.state_dict(), line_rate_hz=8.0, max_shift_px=0)
    _, _, acts = bench.run_scan(smp, ctl, keep=True)
    d = np.stack([dwell_of(a, 512) for a, _ in acts])
    step = float(np.exp(np.abs(np.diff(np.log(d), axis=2)).max()))
    report("a", d.min() >= ctl.lo * (1 - 1e-6) and d.max() <= ctl.hi * (1 + 1e-6) and step <= ctl.ratio * (1 + 1e-6),
           f"limits kept: dwell {1e6 * d.min():.0f}-{1e6 * d.max():.0f} us, neighbour factor {step:.3f}")

    # (b) same net output = rule without shift: identical actions
    rule = sp.SpeedPlanner(line_rate_hz=8.0, max_shift_px=0)
    _, _, acts2 = bench.run_scan(smp, rule, keep=True)
    same = all(np.allclose(x.speed, y.speed) for (x, _), (y, _) in zip(acts, acts2))
    report("b", same, "zero network = rule planner without the shift step, action for action")

    # (c) input uses recorded data only: channels from a LineRecord and the planner's own dwell
    rec = acts[10][1]
    ch = channels(rec, dwell_of(acts[10][0], 512))
    x, base = net_input(np.stack([ch] * N_LINES))
    report("c", x.shape == (N_LINES * N_CH, 512) and np.isfinite(x).all() and abs(float(x[0].mean())) < 1e-4,
           f"input {x.shape}, finite, centred on the last estimate")

    if weights:                                           # (d) trained weights: a short scan in target mode runs
        smp = bench.make_sample("silicon", TRAIN_SEED0 + 6000, "default", (64, 512))
        e = bench.run_scan(smp, NetPlanner(weights, target_error_nm=1.0))
        report("d", bool(np.isfinite(e[:2]).all()), f"trained weights, 64 silicon lines: time {e[0]:.2f} s, error {e[1]:.2f} nm")
    print(f"self-check took {time.perf_counter() - t0:.1f} s")
    if fails:
        print(f"FAILED ({', '.join(fails)})")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_self_check(sys.argv[1] if len(sys.argv) > 1 else None))
