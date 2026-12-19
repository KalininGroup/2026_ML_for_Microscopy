"""Reference controllers run through the same evaluate_controller harness as our method."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from .features import log_spectrum


def stop_at_start(sim):
    sim.stop()


def _sharpness(img) -> float:
    """High-frequency spectral energy relative to low-frequency energy (higher = sharper)."""
    f = log_spectrum(img)
    f = f.reshape(8, 8)            # (angle, band)
    return float(f[:, 4:].mean() - f[:, :2].mean())


def coordinate_hill_climb(sim, max_sweeps=3):
    """Classic operator routine: for focus, then stigX, then stigY, step while sharpness rises."""
    pos = [0, 0, 0]
    best = _sharpness(sim.image)
    for _ in range(max_sweeps):
        moved = False
        for axis in range(3):
            for direction in (1, -1):
                while True:
                    cand = list(pos)
                    cand[axis] += direction
                    val = _sharpness(sim.acquire(*cand))
                    if val > best:
                        best, pos, moved = val, cand, True
                    else:
                        sim.acquire(*pos)          # step back to the best setting
                        break
        if not moved:
            break
    sim.stop()


class PretrainedRL:
    """An ONNX PPO policy. Default: the authors' bundle, trained on ALL 40 volumes (it has seen
    every test volume). Pass bundle_dir to load a policy retrained on one fold's training volumes."""

    def __init__(self, repo: Path, bundle_dir: Path | None = None):
        spec = importlib.util.spec_from_file_location("afas_rl_v2_bench", Path(repo) / "scripts" / "afas_rl_v2.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.CONFIG.update({
            "Z_STEP_DAC": 1.0, "STIG_STEP_DAC": 1.0,           # 1 DAC unit == 1 lattice step
            "FOCUS_MIN_DAC": -1e9, "FOCUS_MAX_DAC": 1e9, "STIG_MAX_DAC": 1e9,
            "SETTLE_T_MIN": 0.0, "SETTLE_ALPHA": 0.0, "VERBOSE": False, "MAX_TIME_SEC": 1e9,
        })
        self.mod = mod
        self.policy = mod.RLPolicy(str(bundle_dir) if bundle_dir else mod.CONFIG["BUNDLE_DIR"])

    class _Adapter:
        def __init__(self, sim):
            self.sim = sim

        def get_focus(self):
            return (float(self.sim.rel_pos[0]), 0.0)

        def set_focus_safe(self, coarse, fine):
            if not self.sim.done:
                d = int(round(coarse - self.sim.rel_pos[0]))
                if d:
                    self.sim.step(dz=d)

        def get_stigmation(self):
            _, x, y = self.sim.rel_pos
            return (float(x), float(y))

        def set_stigmation(self, sx, sy):
            if not self.sim.done:
                _, x, y = self.sim.rel_pos
                dx, dy = int(round(sx - x)), int(round(sy - y))
                if dx or dy:
                    self.sim.step(dx=dx, dy=dy)

        def get_mag(self):
            return 25000.0

    def finish(self, sim):
        """Run the RL policy from wherever the simulator is now, then stop."""
        if sim.done:
            return
        self.mod.CONFIG["MAX_STEPS_TO_TAKE"] = sim.steps_remaining
        self.mod.run_rl_pipeline(self._Adapter(sim), grab_image_fn=lambda _r: sim.image, policy=self.policy)
        sim.stop()

    def __call__(self, sim):
        self.finish(sim)


class JumpThenRL:
    """Hybrid: one physics jump (probes + jump) for the coarse correction, then RL for the exact finish."""

    def __init__(self, pd_controller, rl: PretrainedRL):
        self.pd = pd_controller
        self.rl = rl

    def __call__(self, sim):
        self.pd.coarse_jump(sim)
        self.rl.finish(sim)
