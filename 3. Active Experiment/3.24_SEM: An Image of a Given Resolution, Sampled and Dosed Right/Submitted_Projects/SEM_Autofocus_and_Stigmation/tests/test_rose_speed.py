import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from sem_s1.common import REF_WIDTH_M
from sem_s1.experiments import rose_speed


WD = 0.006
# Half Cs * alpha² shifts from 64 nm to 150 nm on the fake twin.
WD_CORRECTION = (64 - 150) * 1e-9


class FakeTwin:
    """Record the instrument state at each SmartSEM acquisition."""

    def __init__(self):
        self.state = dict(DP_APERTURE="0", AP_WD=WD, AP_STIG_X=0, AP_STIG_Y=0,
                          AP_TWIN_ALPHA=0.008, AP_TWIN_CS=0.002, AP_IPROBE=30e-9)
        self.frames = []

    def Get(self, name, value):
        return 0, self.state[name]

    def Set(self, name, value):
        self.state[name] = value
        if name == "AP_TWIN_CONDENSER":
            self.state.update(AP_TWIN_ALPHA=0.010, AP_TWIN_CS=0.003)
        return 0

    def Execute(self, command):
        self.state["scan"] = command
        return 0

    def Grab(self, x, y, width, height, reduction, path):
        self.frames.append(self.state.copy())
        Image.new("L", (32, 24)).save(path)
        return 0


class TestRoseSpeed(unittest.TestCase):
    def acquire(self, task, *fits):
        twin = FakeTwin()
        estimates = [(WD, 0, 0), *fits]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("sem_s1.common.tempfile.gettempdir", return_value=folder),
            patch.object(rose_speed, "fit", side_effect=[(v, None, 0) for v in estimates]),
        ):
            result = rose_speed.solve(twin, task)
        return twin.frames, result

    def test_acquisition_plan(self):
        for task, store, rate, target_nm in [
            ("S1-a", "1024 * 768", 2, 2),
            ("S1-b", "1024 * 768", 1, 4),
            ("S1-c", "2048 * 1536", 1, 10),
        ]:
            with self.subTest(task=task):
                frames, result = self.acquire(task, (WD, 0, 0))
                self.assertEqual(result["guard"], 0)
                self.assertEqual(len(frames), 5)
                for focus in frames[:-1]:
                    self.assertEqual(focus["DP_IMAGE_STORE"], "512 * 384")
                    self.assertEqual(focus["scan"], "CMD_SCANRATE1")
                    self.assertNotIn("AP_TWIN_CONDENSER", focus)
                final = frames[-1]
                self.assertEqual(final["DP_IMAGE_STORE"], store)
                self.assertEqual(final["scan"], f"CMD_SCANRATE{rate}")
                width = int(store.split()[0])
                pixel_nm = REF_WIDTH_M * 1e9 / (final["AP_MAG"] * width)
                self.assertTrue(target_nm / 3 <= pixel_nm <= target_nm / 2)
                self.assertAlmostEqual(final["AP_WD"], WD + WD_CORRECTION, places=12)

    def test_guard_refits_for_either_warning(self):
        for suspect in [(WD + 0.5e-6, 0, 0), (WD, 0.55e-6, 0.55e-6)]:
            with self.subTest(suspect=suspect):
                frames, result = self.acquire("S1-b", suspect, (WD + 0.1e-6, 0, 0))
                self.assertEqual(result["guard"], 1)
                self.assertEqual(len(frames), 7)
                self.assertAlmostEqual(frames[-1]["AP_WD"], WD + 0.1e-6 + WD_CORRECTION, places=12)
                self.assertEqual(frames[-1]["AP_STIG_X"], 0)
                self.assertEqual(frames[-1]["AP_STIG_Y"], 0)
