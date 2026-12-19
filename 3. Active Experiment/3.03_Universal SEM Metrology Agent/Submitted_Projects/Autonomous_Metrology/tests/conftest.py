import numpy as np
import pytest

from microscopy.instrument import Instrument


class StubSession:
    """Smallest RawSession: fixed readouts, zero image, records submits."""

    def __init__(self):
        self.ro = {"wdMin": 1e-3, "touchAlarm": False, "probeCurrent": 1e-10, "frameTime": 0.5,
                   "stage": {"x": 1e-5, "y": -2e-5, "wd": 0.01, "tilt": 0, "rot": 0}, "pixel": 4e-7,
                   "vacuum": "vac", "beam": True, "focus": 0.0112}
        self.submitted = []
        self.closed = False

    def schema(self):
        return {"controls": [], "actions": []}

    def readouts(self):
        return dict(self.ro)

    def get(self):
        return {"focus": self.ro["focus"]}

    def state(self):
        return {"readouts": self.readouts(), "controls": self.get()}

    def acquire(self):
        return np.zeros((768, 1024), np.uint16), dict(self.ro)

    def set(self, **values):
        return {"ok": True, "applied": values}

    def act(self, name):
        return {"ok": True}

    def wait(self, seconds):
        return {"ok": True}

    def submit(self, **answer):
        self.submitted.append(answer)
        return {"correct": False, "status": "failed"}

    def close(self):
        self.closed = True


@pytest.fixture
def stub_inst():
    return Instrument(StubSession(), max_rps=1e6)
