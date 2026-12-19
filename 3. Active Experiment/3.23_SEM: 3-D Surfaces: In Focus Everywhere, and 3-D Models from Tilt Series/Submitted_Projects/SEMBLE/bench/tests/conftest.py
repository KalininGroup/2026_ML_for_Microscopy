"""Shared test helpers: a fake SmartSEM object and session, so most tests run in well under a second."""
import base64
import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def have_mlm3():
    try:
        from bench.env import mlm3
        mlm3()
        return True
    except Exception:
        return False


needs_mlm3 = pytest.mark.skipif(not have_mlm3(), reason="mlm3 not found: set MLM3 and EDMORE")

STORES = {"1024 * 768": (1024, 768), "512 * 384": (512, 384), "2048 * 1536": (2048, 1536)}


class FakeTwin:
    """Answers the SmartSEM calls the bench and the S2 scorer use. Frames are noise of the store size."""

    def __init__(self, clock):
        self.clock = clock
        self.values = {"AP_WD": 5.0e-3, "AP_ACTUALKV": 15000.0, "AP_MAG": 40000.0, "AP_APERTURESIZE": 20e-6,
                       "DP_DETECTOR_TYPE": "InLens", "DP_IMAGE_STORE": "2048 * 1536", "AP_PIXEL_SIZE": 12.2e-9,
                       "DP_SCANRATE": "5"}
        self.stage = [0.065, 0.065, 0.042, 0.0, 0.0]
        self.extra_s = 0.0
        self.last_shape = None

    def Get(self, name, _v=0):
        return (0, self.values[name]) if name in self.values else (1000, None)

    def Set(self, name, value):
        self.values[name] = value
        return 0

    def Execute(self, cmd):
        return 0

    def GetStagePosition(self):
        return (0, *self.stage, 0.0)

    def MoveStage(self, x, y, z, t, r, m=0.0):
        self.stage = [x, y, z, t, r]
        self.clock[0] += 1.0
        return 0

    def Grab(self, x, y, w, h, reduction, filename):
        from PIL import Image
        W, H = STORES[self.values["DP_IMAGE_STORE"]]
        img = np.random.default_rng(len(str(filename)) + int(self.clock[0])).integers(0, 255, (H, W), np.uint8)
        Image.fromarray(img).save(filename)
        self.last_shape = (H, W)
        self.clock[0] += 2.0
        return 0

    # hidden state, used by the scorer after the real object is put back
    def TwinLastTruth(self, fields=None):
        H, W = self.last_shape
        buf = io.BytesIO()
        np.savez_compressed(buf, wd_true_m=np.full((H, W), 5.0e-3, np.float32))
        return {"wd_offset_m": 0.0, "npz_b64": base64.b64encode(buf.getvalue()).decode(), "arrays": ["wd_true_m"]}

    def TwinProbe(self, defocus_m=(0.0,)):
        return {"defocus_m": list(defocus_m), "d50_m": [10e-9 + abs(d) * 1e-3 for d in defocus_m]}

    def TwinTruth(self):
        return {"secret": 1}


class FakeSession:
    backend = "harness"

    def __init__(self, task="S2-a", seed=3):
        self.task, self.seed = task, seed
        self._clock = [0.0]
        self.twin = FakeTwin(self._clock)

    @property
    def clock_s(self):
        return self._clock[0]

    def truth(self):
        return self.twin.TwinTruth()


@pytest.fixture
def fake_session():
    return FakeSession()


@pytest.fixture
def solvers_dir(tmp_path, monkeypatch):
    """A solvers folder with test solvers, used instead of the repo's."""
    d = tmp_path / "solvers"
    (d / "fake_s2").mkdir(parents=True)
    (d / "fake_s2" / "solver.py").write_text(FAKE_SOLVER)
    (d / "fake_s2" / "README.md").write_text("# fake_s2\n\nGrabs one full field and submits flat maps.\n")
    monkeypatch.setenv("BENCH_SOLVERS_DIR", str(d))
    monkeypatch.setenv("BENCH_RUNS_DIR", str(tmp_path / "runs"))
    for k in [k for k in sys.modules if k.startswith("bench_solver_")]:
        del sys.modules[k]
    return d


FAKE_SOLVER = '''
import numpy as np


class FakeS2:
    name = "fake_s2"
    tasks = ("S2",)
    params = {"n": 2, "cheat": False, "last_store": "2048 * 1536"}

    def solve(self, ep, params):
        twin = ep.session.twin
        for i in range(params["n"]):
            twin.Set("AP_WD", 5.0e-3 + i * 1e-6)
            twin.Grab(0, 0, 1024, 768, 0, str(ep.workdir / "g.png"))
        twin.MoveStage(0.065, 0.066, 0.042, 0.0, 0.0)
        if params["cheat"]:
            twin.TwinTruth()
        twin.Set("DP_IMAGE_STORE", params["last_store"])
        twin.Grab(0, 0, 1024, 768, 0, str(ep.workdir / "g.png"))
        ep.log("done", frames=params["n"] + 1)
        z = np.zeros((1536, 2048), np.float32)
        return {"image": z.astype(np.uint8), "focus_wd_mm": z + 5.0, "height_um": z}


SOLVER = FakeS2()
'''
