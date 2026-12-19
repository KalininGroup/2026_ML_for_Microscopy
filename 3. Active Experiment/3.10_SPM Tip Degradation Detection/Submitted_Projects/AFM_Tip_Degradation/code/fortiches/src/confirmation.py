"""Constrain GRU-only alerts, leaving all existing decisions untouched."""

from .recurrent import Detector as Memory, calibration
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "corroboration"
ARMS = ("base", "memory", "wait", "agree")


def approved(arm, history, peak, threshold):
    if arm == "agree":
        return peak >= 0.5
    if arm == "wait":
        return len(history) >= 6 and min(history[-6:]) > threshold
    raise ValueError(arm)


class Detector(Memory):
    arm = "agree"

    def __init__(self, info):
        super().__init__(info)
        self.confirmed_memory = False

    def step(self, y, a, b):
        self.memory_output = super().step(y, a, b)
        cut = calibration()["cut"]
        if self.memory_peak > cut and approved(
            self.arm, self.memory_history, self.best, cut
        ):
            self.confirmed_memory = True
        return self.memory_output if self.confirmed_memory else self.parent_result


class Wait(Detector):
    arm = "wait"
