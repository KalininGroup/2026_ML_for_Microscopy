"""Acquisition plan, dose planning and configuration of the submitted controller (no simulator needed)."""
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from sem_s1.common import E
from sem_s1.profile import load_instrument, load_tasks
from sem_s1.solvers import rose_adaptive

WD = 0.006
GOOD_COV = np.diag([10e-9, 12e-9, 12e-9]) ** 2


class FakeTwin:
    """Records the instrument state at every Grab; the probe gets wider as the current rises."""

    def __init__(self):
        self.state = dict(DP_APERTURE="0", AP_WD=WD, AP_STIG_X=0.0, AP_STIG_Y=0.0, AP_IPROBE=8.7e-9,
                          AP_TWIN_ALPHA=7.8e-3, AP_TWIN_CS=1.78e-3, AP_PROBE_SIZE=0.65e-9)
        self.frames = []

    def Get(self, name, value):
        return 0, self.state[name]

    def Set(self, name, value):
        self.state[name] = value
        if name == "AP_IPROBE":
            self.state["AP_TWIN_ALPHA"] = 7.8e-3 * math.sqrt(value / 8.7e-9) ** 0.5
        return 0

    def Execute(self, command):
        self.state["scan"] = command
        return 0

    def Grab(self, x, y, width, height, reduction, path):
        self.frames.append(dict(self.state))
        Image.new("L", (32, 24)).save(path)
        return 0


def run(task, fits, instrument=None, tasks=None):
    twin = FakeTwin()
    results = [((WD, 0.0, 0.0), None, 0)] + [(f, GOOD_COV, 0) for f in fits]
    with tempfile.TemporaryDirectory() as d, \
            patch("sem_s1.common.tempfile.gettempdir", return_value=d), \
            patch.object(rose_adaptive, "fit", side_effect=results):
        info = rose_adaptive.solve(twin, task, instrument=instrument, tasks=tasks)
    return twin, info


class TestConfiguration(unittest.TestCase):
    def test_profiles_load(self):
        twin, real = load_instrument(), load_instrument("gemini500_real.yaml")
        self.assertEqual(twin["optics_source"], "readback")
        self.assertEqual(real["optics_source"], "table")
        for kv in (5.0, 15.0):
            self.assertLess(real.current_limits(kv)[1], twin.current_limits(kv)[1])
        self.assertEqual(real.current_limits(5.0)[1], 5.06e-9)              # per-kV table
        self.assertEqual(real["scan_dwell_s"], twin["scan_dwell_s"])           # inherited via `extends`

    def test_task_defaults_are_merged(self):
        tasks = load_tasks()
        self.assertEqual(set(tasks), {"S1-a", "S1-b", "S1-c"})
        for spec in tasks.values():
            self.assertIn("guard", spec)
            self.assertTrue(2.0 < spec["pitch_factor"] < 3.0)

    def test_missing_key_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.yaml"
            p.write_text("name: incomplete\n")
            with self.assertRaises(ValueError):
                load_instrument(p)


class TestDosePlanner(unittest.TestCase):
    def test_plan_meets_cnr_within_current_limits(self):
        tasks = load_tasks()
        for profile in ("gemini500_twin.yaml", "gemini500_real.yaml"):
            tool = load_instrument(profile)
            for name, task in tasks.items():
                with self.subTest(profile=profile, task=name):
                    plan = rose_adaptive.plan_exposure(tool, task)
                    lo, hi = tool.current_limits(task["eht_kv"])
                    self.assertLessEqual(plan["current_A"], hi)
                    cnr = task["cnr_per_sqrt_e"] * math.sqrt(plan["current_A"] * tool.dwell[plan["rate"]] / E)
                    self.assertGreaterEqual(cnr, 0.999 * task["cnr_min"] * task["cnr_margin"])
                    if plan["rate"] > 0:          # the next faster rate would need more current than allowed
                        self.assertGreater(plan["electrons"] * E / tool.dwell[plan["rate"] - 1], hi)

    def test_lower_current_limit_scans_slower(self):
        task = load_tasks()["S1-a"]
        fast = rose_adaptive.plan_exposure(load_instrument(), task)["rate"]
        slow = rose_adaptive.plan_exposure(load_instrument("gemini500_real.yaml"), task)["rate"]
        self.assertGreater(slow, fast)


class TestAcquisition(unittest.TestCase):
    def test_plan_without_guard(self):
        tasks, tool = load_tasks(), load_instrument()
        for name in tasks:
            with self.subTest(task=name):
                twin, info = run(name, [(WD, 0.0, 0.0)])
                self.assertEqual(info["guard"], 0)
                self.assertEqual(len(twin.frames), 5)                     # 2 coarse, 2 fine, 1 final
                for f in twin.frames[:-1]:
                    self.assertEqual(f["DP_IMAGE_STORE"], tool["focus_store"])
                final, task = twin.frames[-1], tasks[name]
                self.assertEqual(final["DP_IMAGE_STORE"], task["store"])
                self.assertEqual(final["scan"], "CMD_SCANRATE%d" % info["rate"])
                pixel_nm = tool["reference_width_m"] * 1e9 / (final["AP_MAG"] * task["width"])
                self.assertAlmostEqual(pixel_nm, task["target_nm"] / task["pitch_factor"], places=9)
                self.assertGreaterEqual(info["cnr_planned"], task["cnr_min"] * task["cnr_margin"] * 0.999)

    def test_guard_adds_one_pair(self):
        for suspect in [(WD + 0.6e-6, 0.0, 0.0), (WD, 0.6e-6, 0.6e-6)]:
            with self.subTest(suspect=suspect):
                twin, info = run("S1-b", [suspect, (WD + 0.1e-6, 0.0, 0.0)])
                self.assertEqual(info["guard"], 1)
                self.assertEqual(len(twin.frames), 7)

    def test_guard_on_fit_uncertainty(self):
        task = load_tasks()["S1-a"]
        bad = np.diag([1e-6, 1e-6, 1e-6]) ** 2
        self.assertEqual(rose_adaptive.guard_reasons(task, WD, WD, (0, 0), GOOD_COV), [])
        self.assertIn("sigma_focus", rose_adaptive.guard_reasons(task, WD, WD, (0, 0), bad))
        self.assertIn("sigma_focus", rose_adaptive.guard_reasons(task, WD, WD, (0, 0), np.diag([np.inf] * 3)))

    def test_moves_are_clamped(self):
        tool = load_instrument()
        twin, info = run("S1-a", [(WD + 1e-3, 0.0, 0.0), (WD + 1e-3, 50e-6, -50e-6)])
        self.assertLessEqual(abs(twin.frames[-1]["AP_WD"] - WD), tool["max_wd_move_m"] + 1e-12)
        self.assertTrue(all(abs(v) <= tool["max_stig_step_pct"] for v in info["stig"]))

    def test_iterative_stigmation_on_real_profile(self):
        tool = load_instrument("gemini500_real.yaml")
        twin = FakeTwin()
        for key in ("AP_TWIN_ALPHA", "AP_TWIN_CS", "AP_PROBE_SIZE"):
            del twin.state[key]
        large = (WD, 0.5e-6, 0.3e-6)                              # |A1| above stig_verify_above_um
        results = [((WD, 0.0, 0.0), None, 0), (large, GOOD_COV, 0), ((WD, 0.05e-6, 0.0), GOOD_COV, 0)]
        with tempfile.TemporaryDirectory() as d, \
                patch("sem_s1.common.tempfile.gettempdir", return_value=d), \
                patch.object(rose_adaptive, "fit", side_effect=results):
            info = rose_adaptive.solve(twin, "S1-a", instrument=tool)
        self.assertEqual(info["stig_verified"], 1)
        self.assertEqual(len(twin.frames), 7)                    # 2 coarse, 2 fine, 2 verification, 1 final
        _, info = run("S1-a", [large])                            # twin profile: no verification pair
        self.assertEqual(info["stig_verified"], 0)

    def test_real_profile_needs_no_twin_readbacks(self):
        twin = FakeTwin()
        for key in ("AP_TWIN_ALPHA", "AP_TWIN_CS", "AP_PROBE_SIZE"):
            del twin.state[key]
        results = [((WD, 0.0, 0.0), None, 0), ((WD, 0.0, 0.0), GOOD_COV, 0)]
        with tempfile.TemporaryDirectory() as d, \
                patch("sem_s1.common.tempfile.gettempdir", return_value=d), \
                patch.object(rose_adaptive, "fit", side_effect=results):
            info = rose_adaptive.solve(twin, "S1-a", instrument="gemini500_real.yaml")
        self.assertLessEqual(info["current_nA"], 8.67 + 1e-9)
        self.assertEqual(info["warnings"], "")


if __name__ == "__main__":
    unittest.main()
