"""Track T: live second apex for the viewer's tip panel (track B's interface, supervisor's entry 2026-12-16 16:10). Display only.

    from copilot.learned.second_apex import LiveSecondApex
    live = LiveSecondApex()                     # weights: models/second_apex.pt (or checkpoint=...)
    live.reset(header); ...; live.alarm(line); answer = live.step(record)    # SecondApex or None

After `alarm(line)` an answer every `every` lines (the first `every` lines after the alarm), from the last 128 recorded lines
(lines before the alarm included: the network was trained with the change anywhere in its window). Scans narrower than 512 px
or fewer than 128 recorded lines: `present=None`. CPU, fixed threads, the same answer on every run.
Weights: a network with shift bins only (t7) cannot tell presence: `present=None`, and the shift goes to `candidate` only. A
network with the "no second apex" class (t9) sets `present` and `confidence` = 1 - P(no second apex), and fills du/dv/recess.
Sign convention as `contracts.Lobe` (du along the line, dv across lines, nm; recess >= 0 nm lower than the main apex).
Simulation only; at 1 nm pixels the shift is placed right in about 1 of 10 windows (t7: 6 %, synthetic 18 %); at 5 nm in about 4 of 5.
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from copilot.learned.data import CONTEXT, WIDTH, prepare
from copilot.learned.tipnet import TipNet

MODEL = Path(__file__).with_name("models") / "second_apex.pt"
BIN, HX_NM, HY_NM = 2.5, 75.0, 45.0
NX, NY = int(2 * HX_NM / BIN) + 1, int(2 * HY_NM / BIN) + 1
THREADS = 4


@dataclass(frozen=True)
class SecondApex:
    line: int                      # last line used
    first_line: int                # first line of the window
    present: bool | None           # None: cannot tell (no presence answer, or too few lines / too narrow)
    confidence: float | None       # 0 to 1, for present; None if present is None
    du_nm: float | None = None     # these three only if present is True
    dv_nm: float | None = None
    recess_nm: float | None = None
    candidate: tuple[float, float, float] | None = None   # (du, dv, recess) best guess even when present is not True


class _Net(TipNet):
    """TipNet trunk with the shift bins (plus the "no second apex" class if trained) and the height difference."""

    def __init__(self, n_out: int):
        super().__init__()
        self.pos, self.dz = nn.Linear(384, n_out), nn.Linear(384, 1)

    def forward(self, x, px):
        h = super().forward(x, px)["_trunk"].float()
        return self.pos(h), self.dz(h)[:, 0]


def load(checkpoint: str | Path | None = None) -> tuple[_Net, bool]:
    """(network, has_presence). Keys of the unused dense map head are dropped."""
    ck = torch.load(Path(checkpoint or os.environ.get("SECOND_APEX_MODEL", MODEL)), map_location="cpu", weights_only=True)
    sd = {k: v for k, v in ck.get("model", ck).items() if not k.startswith("dense")}
    n_out = sd["pos.weight"].shape[0]
    if n_out not in (NX * NY, NX * NY + 1):
        raise ValueError(f"unexpected head size {n_out}")
    net = _Net(n_out)
    net.load_state_dict(sd)
    return net.eval(), n_out == NX * NY + 1


def averaged_view(trace, retrace, f: int) -> np.ndarray:
    """(2, 128, 512) float32: the given lines (newest last) averaged over f x f blocks over the full width, rows median-free, tiled to
    512 columns, top rows zero where fewer than 128 f lines exist. Same as scratches/t11_view1nm.view on the last 128 f lines."""
    out = []
    for img in (trace, retrace):
        a = np.asarray(img, np.float64)[-CONTEXT * f:]
        n = a.shape[1] // f * f
        a = a[a.shape[0] % f:, :n]
        b = a.reshape(a.shape[0] // f, f, n // f, f).mean((1, 3))
        b = b - np.median(b, axis=1, keepdims=True)
        b = np.tile(b, (1, -(-WIDTH // b.shape[1])))[:, :WIDTH]
        x = np.zeros((CONTEXT, WIDTH), np.float32)
        x[CONTEXT - len(b):] = b[-CONTEXT:]
        out.append(x)
    return np.stack(out)


class LiveSecondApex:
    def __init__(self, checkpoint: str | Path | None = None, every: int = 16, threads: int = THREADS, view: int | None = None):
        """view: None = the raw 128-line window (t7, t9 weights); 2 or 4 = the averaged view of t11 / t12 (the last 128 * view lines,
        full width, averaged over view x view pixel blocks, rows median-free, tiled to 512 columns, missing lines zero; pixel size view)."""
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        torch.backends.mha.set_fastpath_enabled(False)
        self.net, self.has_presence = load(checkpoint)
        self.every, self.view = int(every), (int(view) if view else None)
        self.reset()

    def reset(self, header=None) -> None:
        n = CONTEXT * (self.view or 1)
        self._trace, self._retrace = deque(maxlen=n), deque(maxlen=n)
        self._alarm = None

    def alarm(self, line: int) -> None:
        self._alarm = int(line)

    @torch.inference_mode()
    def _answer(self, line: int, px: float) -> SecondApex:
        tr, rt = np.stack(self._trace), np.stack(self._retrace)
        if self.view:
            x, px = averaged_view(tr, rt, self.view), float(self.view)
        else:
            c0 = (tr.shape[1] - WIDTH) // 2
            x = prepare(tr[:, c0:c0 + WIDTH], rt[:, c0:c0 + WIDTH], CONTEXT - 1, 0)
        logits, dz = self.net(torch.from_numpy(x.astype(np.float32))[None], torch.tensor([float(px)]))
        p = torch.softmax(logits[0].double(), 0)
        a = int(p[:NX * NY].argmax())
        cand = ((a % NX - NX // 2) * BIN, (a // NX - NY // 2) * BIN, max(float(dz[0]), 0.0))
        first = line - len(self._trace) + 1
        if not self.has_presence:
            return SecondApex(line, first, None, None, candidate=cand)
        none = float(p[NX * NY])
        present = int(p.argmax()) != NX * NY
        if present:
            return SecondApex(line, first, True, 1 - none, *cand, candidate=cand)
        return SecondApex(line, first, False, 1 - none, candidate=cand)

    def step(self, record) -> SecondApex | None:
        self._trace.append(np.array(record.height_trace, np.float64))
        self._retrace.append(np.array(record.height_retrace, np.float64))
        line = int(record.line)
        if self._alarm is None or line <= self._alarm or (line - self._alarm) % self.every:
            return None
        if self.view:
            if self._trace[-1].size < WIDTH // 2:
                return SecondApex(line, max(line - len(self._trace) + 1, 0), None, None)
        elif len(self._trace) < CONTEXT or self._trace[-1].size < WIDTH:
            return SecondApex(line, max(line - len(self._trace) + 1, 0), None, None)
        return self._answer(line, float(record.pixel_size_nm))


def _self_check(checkpoint=None, seeds=range(500, 506), view=None) -> None:
    import time
    from copilot.mcp.real import double_tip, real_scene
    live = LiveSecondApex(checkpoint, view=view)
    rows, times = {"double": [], "blunt": [], "fresh": []}, []
    for sd in seeds:
        tip = double_tip(sd)
        for kind, make, i in (("double", real_scene(seed=sd, tip_after=tip), 0), ("blunt", real_scene(seed=sd), 0),
                              ("fresh", real_scene(seed=sd), 1)):
            world = make(i)
            live.reset()
            got = []
            for y in range(512):
                rec = world.step()
                if y == 200:
                    live.alarm(200)
                t0 = time.perf_counter()
                a = live.step(rec)
                if a is not None:
                    times.append(time.perf_counter() - t0)
                    got.append(a)
            assert [a.line for a in got][:4] == [216, 232, 248, 264] and all(a.first_line == max(a.line - CONTEXT * (view or 1) + 1, 0) for a in got)
            first4 = got[:4]
            if kind == "double":
                lob = tip.lobes[0]
                ok = [a.candidate is not None and np.hypot(a.candidate[0] - lob.du_nm, a.candidate[1] - lob.dv_nm) <= 5 for a in first4]
                rows[kind].append((any(a.present for a in first4), any(ok), ok))
            else:
                rows[kind].append((any(a.present for a in first4), None, None))
    # repeatable: the same scan again gives the same answers
    world = real_scene(seed=500, tip_after=double_tip(500))(0)
    live.reset(); again = []
    for y in range(280):
        rec = world.step()
        if y == 200:
            live.alarm(200)
        a = live.step(rec)
        if a:
            again.append(a)
    first = [a for a in again]
    world = real_scene(seed=500, tip_after=double_tip(500))(0)
    live.reset(); twice = []
    for y in range(280):
        rec = world.step()
        if y == 200:
            live.alarm(200)
        a = live.step(rec)
        if a:
            twice.append(a)
    assert first == twice
    n = len(rows["double"])
    print(f"ok   answers at lines 216/232/248/264 after an alarm at 200, repeatable; CPU per call median {np.median(times):.3f} s, "
          f"max {max(times):.3f} s ({THREADS} threads); presence answer: {live.has_presence}")
    print(f"     demo scene seeds {seeds.start}-{seeds.stop - 1}: double tip, candidate shift within 5 nm in any of the first 4 answers: "
          f"{sum(r[1] for r in rows['double'])} of {n} (per answer {np.mean([o for r in rows['double'] for o in r[2]]):.0%}); "
          f"present True: double {sum(bool(r[0]) for r in rows['double'])}, blunt {sum(bool(r[0]) for r in rows['blunt'])}, "
          f"fresh {sum(bool(r[0]) for r in rows['fresh'])} of {n}")
    print("all checks passed")


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--view=")]
    v = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--view=")), None)
    _self_check(args[0] if args else None, view=v)
