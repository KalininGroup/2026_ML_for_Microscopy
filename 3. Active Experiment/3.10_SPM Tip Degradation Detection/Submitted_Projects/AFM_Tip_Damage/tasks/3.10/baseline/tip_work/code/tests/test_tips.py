"""Run directly, with one optional --break-* flag, or via unittest discovery.

--break-catalog      two catalog IDs share the same geometry
--break-session      the sampler restores the nominal tip on the final row
--break-onset        schedules degrade one line before the recorded onset
--break-orientation  kernels come back with the u and v axes swapped
--break-seed         the sampler ignores its seed
"""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulator import tips
from simulator.tips import TipState

DEGRADED = tips.CLASSES[1:]
DOUBLE = TipState(second_apex=(7, -3, 1.5, 2.0))
DEBRIS = TipState(debris=(10, 4, 1.0, 8.0, 2.0, 90.0))
CLUSTER = TipState(debris=(0, 0, 0, 8, 4, 0),
                   debris_cluster=((32, -20, 1, 20, 8, 30), (-14, 3, 2, 5, 9, 10)))
VARIED = (CLUSTER, TipState(), TipState(radius_nm=35), DOUBLE, DEBRIS,
          TipState(radius_nm=10, half_angle_deg=30, plateau_radius_nm=6),
          TipState(radius_nm=4, profile="paraboloid"),
          TipState(second_apex=(30, -20, 2, 3), debris=(25, 10, 1, 20, 6, 30)))


class KernelTests(unittest.TestCase):
    def test_nominal_kernel_contract(self):
        for pitch in (1, 5):
            with self.subTest(pitch=pitch):
                k = tips.tip_kernel(TipState(), pitch, 12)
                self.assertEqual(k.shape, (25, 25))
                self.assertEqual(k.dtype, np.float32)
                self.assertEqual(k[12, 12], 0)
                self.assertEqual(np.count_nonzero(k == 0), 1)
                self.assertTrue((k <= 0).all())
                for same in (k.T, k[::-1], k[:, ::-1]):
                    np.testing.assert_array_equal(k, same)

    def test_sphere_capped_cone_geometry(self):
        # R = 10, half-angle 30 deg: cap meets cone at r = 8.66, depth 5.
        k = tips.tip_kernel(TipState(radius_nm=10, half_angle_deg=30), 1, 40)
        self.assertEqual(k[40, 46], -2)  # 6-8-10 triangle
        self.assertEqual(k[40, 48], -4)
        self.assertEqual(k[43, 44], k[40, 45])
        self.assertAlmostEqual(float(k[40, 60] - k[40, 70]), 10 / np.tan(np.pi / 6),
                               places=4)
        meet = 10 * np.cos(np.pi / 6)
        d = tips._depth(np.array([meet - 1e-6, meet, meet + 1e-6]), 10, 30, "cone")
        self.assertAlmostEqual(d[1], 5)
        for slope in np.diff(d) / 1e-6:
            self.assertAlmostEqual(slope, 1 / np.tan(np.pi / 6), places=4)

    def test_paraboloid_geometry(self):
        k = tips.tip_kernel(TipState(radius_nm=4, profile="paraboloid"), 1, 9)
        self.assertEqual(k[9, 13], -2)
        self.assertEqual(k[12, 13], -3.125)
        np.testing.assert_array_equal(k, k.T)

    def test_plateau_is_a_flat_cut(self):
        sharp = TipState(radius_nm=10, half_angle_deg=30)
        k = tips.tip_kernel(TipState(radius_nm=10, half_angle_deg=30,
                                     plateau_radius_nm=6), 1, 30)
        r = np.hypot(*np.mgrid[-30:31, -30:31])
        self.assertTrue((k[r <= 6] == 0).all())
        self.assertTrue((k[r > 6] < 0).all())
        np.testing.assert_allclose(
            k, np.minimum(tips.tip_kernel(sharp, 1, 30) + 2, 0), atol=1e-5)

    def test_common_offsets_agree_across_pitches(self):
        for state in VARIED:
            with self.subTest(state=state):
                np.testing.assert_array_equal(tips.tip_kernel(state, 5, 12),
                                              tips.tip_kernel(state, 1, 60)[::5, ::5])

    def test_second_apex_position_and_orientation(self):
        k = tips.tip_kernel(DOUBLE, 1, 20)
        self.assertEqual(k[20, 20], 0)
        self.assertEqual(k[20 - 3, 20 + 7], -1.5)  # row is v, column is u
        main = tips.tip_kernel(TipState(), 1, 40)
        self.assertEqual(k[20 + 3, 20 - 7], main[40 + 3, 40 - 7])
        shifted = main[23:64, 13:54] - 1.5  # main(u - 7, v + 3) - dz
        np.testing.assert_allclose(k, np.maximum(main[20:61, 20:61], shifted),
                                   atol=1e-5)

    def test_debris_lobe_position_and_anisotropy(self):
        # Rotated 90 deg: curvature radius 8 along v and 2 along u.
        k = tips.tip_kernel(DEBRIS, 1, 20)
        self.assertEqual(k[20, 20], 0)
        self.assertAlmostEqual(float(k[24, 30]), -1, places=5)
        self.assertAlmostEqual(float(k[28, 30]), -2, places=5)
        self.assertAlmostEqual(float(k[24, 32]), -2, places=5)
        self.assertAlmostEqual(float(k[30, 24]), -12.25, places=5)  # -1 - 36/16 - 36/4
        self.assertTrue((k <= 0).all())

    def test_cluster_contacts_and_support_at_known_offsets(self):
        k = tips.tip_kernel(CLUSTER, 1, 60)
        self.assertEqual(k[60, 60], 0)
        self.assertEqual(k[40, 92], -1)
        self.assertEqual(k[63, 46], -2)
        # The remote lobe remains reachable on a surface of 2 nm relief.
        self.assertGreaterEqual(tips.support_radius_nm(CLUSTER, 2), np.hypot(32, -20))
        self.assertLess(k[80, 28], -2)

    def test_support_radius_bounds_the_reachable_tip(self):
        for state in VARIED:
            for relief in (5, 50, 120):
                with self.subTest(state=state, relief=relief):
                    reach = tips.support_radius_nm(state, relief)
                    h = int(np.ceil(reach)) + 15
                    k = tips.tip_kernel(state, 1, h)
                    r = np.hypot(*np.mgrid[-h:h + 1, -h:h + 1])
                    self.assertTrue((k[r > reach] <= -relief + 1e-3).all())
                    if not (state.second_apex or state.debris):
                        self.assertTrue((k[r > reach - 1.5] > -relief).any())
        self.assertEqual(tips.half_width_px(VARIED, 5, 50), int(np.ceil(
            max(tips.support_radius_nm(s, 50) for s in VARIED) / 5)))


class ScheduleTests(unittest.TestCase):
    def test_clean(self):
        base = TipState()
        rows = tips.tip_schedule("clean", base=base)
        self.assertEqual(len(rows), 1024)
        self.assertTrue(all(row is base for row in rows))
        radius = tips.radius_per_line(rows)
        self.assertEqual((radius.shape, radius.dtype), ((1024,), np.float32))
        self.assertTrue((radius == 2).all())

    def test_gradual_blunting_ramp(self):
        base = TipState()
        rows = tips.tip_schedule("gradual_blunting", 300, base=base,
                                 max_radius_nm=20, rate_nm_per_line=0.25)
        self.assertTrue(all(row is base for row in rows[:301]))
        radius = tips.radius_per_line(rows)
        np.testing.assert_array_equal(radius[300:373], 2 + 0.25 * np.arange(73))
        self.assertTrue((radius[372:] == 20).all())
        self.assertTrue(all(row is rows[372] for row in rows[372:]))
        self.assertEqual(rows[-1], TipState(radius_nm=20))

    def test_abrupt_fracture_step_and_transient(self):
        base = TipState()
        rows = tips.tip_schedule("abrupt_fracture", 500, base=base, radius_nm=25,
                                 plateau_radius_nm=8, z_transient_nm=-4)
        post = TipState(radius_nm=25, plateau_radius_nm=8)
        self.assertTrue(all(row is base for row in rows[:500]))
        self.assertEqual(rows[500], TipState(radius_nm=25, plateau_radius_nm=8,
                                             z_offset_nm=-4))
        self.assertTrue(all(row == post for row in rows[501:]))
        flat = tips.tip_schedule("abrupt_fracture", 0, n_lines=4, plateau_radius_nm=5)
        self.assertEqual(flat, [TipState(plateau_radius_nm=5)] * 4)

    def test_double_tip_appears_at_onset(self):
        base = TipState()
        rows = tips.tip_schedule("double_tip", 200, base=base, offset_nm=(12, -5, 1))
        self.assertTrue(all(row is base for row in rows[:200]))
        post = TipState(second_apex=(12, -5, 1, 2.0))
        self.assertTrue(all(row == post for row in rows[200:]))

    def test_debris_pickup_and_detachment(self):
        base = TipState()
        kwargs = dict(base=base, offset_nm=(9, 2, 0.5), lobe_radii_nm=(12, 6),
                      angle_deg=40, z_jump_nm=3)
        loaded = TipState(debris=(9, 2, 0.5, 12, 6, 40), z_offset_nm=3)
        rows = tips.tip_schedule("debris_pickup", 150, **kwargs)
        self.assertTrue(all(row is base for row in rows[:150]))
        self.assertTrue(all(row == loaded for row in rows[150:]))
        rows = tips.tip_schedule("debris_pickup", 150, detach_line=400, **kwargs)
        self.assertTrue(all(row == loaded for row in rows[150:400]))
        self.assertTrue(all(row is base for row in rows[400:]))
        rows = tips.tip_schedule("debris_pickup", 150, detach_line=400,
                                 detach_fraction=0.5, **kwargs)
        part = TipState(debris=(9, 2, 0.5, 6, 3, 40), z_offset_nm=1.5)
        self.assertTrue(all(row == part for row in rows[400:]))

    def test_cluster_partial_detachment_and_legacy_replay(self):
        for jump in (0, -3):
            rows = tips.tip_schedule("debris_pickup", 2, n_lines=12, offset_nm=(0, 0, 0),
                                     lobe_radii_nm=(8, 4), debris_cluster=CLUSTER.debris_cluster,
                                     z_jump_nm=jump, detach_line=8, detach_fraction=0.5)
            self.assertEqual(rows[1], TipState())
            self.assertEqual(rows[2].debris_lobes, CLUSTER.debris_lobes)
            self.assertEqual(rows[2].z_offset_nm, jump)
            for before, after in zip(rows[2].debris_lobes, rows[8].debris_lobes, strict=True):
                self.assertEqual(after, (*before[:3], before[3] / 2, before[4] / 2, before[5]))
            self.assertEqual(rows[8].z_offset_nm, jump / 2)

    def test_tip_is_nominal_before_onset_and_changed_after(self):
        for kind in DEGRADED:
            for seed in range(8):
                with self.subTest(kind=kind, seed=seed):
                    base = TipState()
                    rows, meta = tips.sample_tip_schedule(kind, seed=seed, base=base)
                    onset = meta["onset_line"]
                    self.assertTrue(all(row is base for row in rows[:onset]))
                    last = rows[-1]
                    self.assertFalse(np.array_equal(tips.tip_kernel(last, 1, 45),
                                                    tips.tip_kernel(base, 1, 45)))


class SamplerTests(unittest.TestCase):
    def test_specified_ranges_and_metadata_replay(self):
        for class_id, kind in enumerate(tips.CLASSES):
            for seed in range(60):
                pitch = (1.0, 5.0)[seed % 2]
                with self.subTest(kind=kind, seed=seed):
                    rows, meta = tips.sample_tip_schedule(kind, seed=seed,
                                                          pixel_size_nm=pitch)
                    meta = json.loads(json.dumps(meta))
                    onset, p = meta["onset_line"], meta["tip_params"]
                    self.assertEqual(meta["degradation_class"], class_id)
                    self.assertEqual(meta["seed"], seed)
                    self.assertEqual(len(rows), 1024)
                    self.assertEqual(tips.tip_schedule(kind, onset, **p), rows)
                    if kind == "clean":
                        self.assertEqual((onset, meta["detach_line"]), (-1, -1))
                        continue
                    self.assertTrue(103 <= onset <= 921)
                    final = tips.radius_per_line(rows)[-1]
                    if kind == "gradual_blunting":
                        self.assertTrue(10 <= p["max_radius_nm"] <= 35)
                        elapsed = len(rows) - 1 - onset
                        expected = min(p["max_radius_nm"], 2 + elapsed * p["rate_nm_per_line"])
                        self.assertEqual(final, np.float32(expected))
                    elif kind == "abrupt_fracture":
                        self.assertTrue(final == 2 or 10 <= final <= 40)
                        self.assertTrue(final > 2 or p["plateau_radius_nm"] > 0)
                    elif kind == "double_tip":
                        du, dv, dz = p["offset_nm"]
                        self.assertEqual((du % pitch, dv % pitch), (0, 0))
                        self.assertGreater(np.hypot(du, dv), 0)
                        self.assertGreaterEqual(dz, 0)
                    if kind == "debris_pickup":
                        active = rows[onset]
                        self.assertGreaterEqual(len(active.debris_lobes), 3)
                        self.assertTrue(all(row.z_offset_nm == 0 for row in rows))
                        self.assertIn(p["debris_shape_id"], tips.DEBRIS_CATALOG)
                    self.assertEqual(meta["detach_line"], -1)

    def test_strict_onset_endpoints(self):
        # Fixed PCG64 seeds exercising both extreme legal rows in each class.
        seeds = ((401, 823), (126, 231), (2107, 1317), (168, 655))
        for kind, endpoints in zip(DEGRADED, seeds):
            for seed, expected in zip(endpoints, (103, 921)):
                with self.subTest(kind=kind, seed=seed):
                    _, meta = tips.sample_tip_schedule(kind, seed=seed)
                    self.assertEqual(meta["onset_line"], expected)
        # Includes exact decimal boundaries (40) and fractional ones (41).
        for n in (40, 41):
            legal = {y for y in range(n) if n < 10*y < 9*n}
            for kind in DEGRADED:
                seen = {tips.sample_tip_schedule(kind, seed=i, n_lines=n)[1]["onset_line"]
                        for i in range(350)}
                self.assertEqual(seen, legal)

    def test_session_persistence_and_rescan_handoff(self):
        for kind in DEGRADED:
            for seed in range(30):
                rows, meta = tips.sample_tip_schedule(kind, seed=seed, n_lines=128)
                y = meta["onset_line"]
                with self.subTest(kind=kind, seed=seed):
                    if kind == "gradual_blunting":
                        self.assertEqual(rows[y], rows[y-1])
                        radii = tips.radius_per_line(rows[y:])
                        self.assertGreater(radii[1], radii[0])
                        self.assertTrue(np.all(np.diff(radii) >= 0))
                    else:
                        self.assertNotEqual(rows[y], rows[y-1])
                        self.assertTrue(all(state is rows[y] for state in rows[y:]))
                    for cut in (y-1, y+1, len(rows)-1):
                        followup = tips.hold_tip_state(rows[cut], 37)
                        self.assertEqual(len(followup), 37)
                        self.assertTrue(all(state is rows[cut] for state in followup))

    def test_catalog_selection_replay_and_distinct_footprints(self):
        selected = {}
        for seed in range(120):
            rows, meta = tips.sample_tip_schedule("debris_pickup", seed=seed, n_lines=40)
            name = meta["tip_params"]["debris_shape_id"]
            self.assertEqual(rows[-1], selected.setdefault(name, rows[-1]))
        self.assertEqual(set(selected), set(tips.DEBRIS_CATALOG))
        self.assertEqual(len(selected), 10)
        for pitch in (1, 5):
            masks = {}
            for name, state in selected.items():
                # Above-substrate silhouette of an 8 nm isolated spike.
                mask = tips.tip_kernel(state, pitch, 100 // pitch) > -8
                for other, previous in masks.items():
                    with self.subTest(pitch=pitch, shapes=(name, other)):
                        overlap = (mask & previous).sum() / (mask | previous).sum()
                        self.assertLess(overlap, 0.85)
                masks[name] = mask

    def test_seed_replay_and_variation(self):
        for kind in DEGRADED:
            with self.subTest(kind=kind):
                first = tips.sample_tip_schedule(kind, seed=12)
                second = tips.sample_tip_schedule(kind, seed=13)
                self.assertEqual(tips.sample_tip_schedule(kind, seed=12), first)
                self.assertNotEqual(first[0], second[0], "seed change had no effect")


class InvalidInputTests(unittest.TestCase):
    def test_invalid_inputs(self):
        cases = [
            (ValueError, TipState, dict(radius_nm=0)),
            (ValueError, TipState, dict(radius_nm=np.inf)),
            (ValueError, TipState, dict(half_angle_deg=0)),
            (ValueError, TipState, dict(half_angle_deg=90)),
            (ValueError, TipState, dict(profile="pyramid")),
            (ValueError, TipState, dict(plateau_radius_nm=-1)),
            (ValueError, TipState, dict(z_offset_nm=np.nan)),
            (ValueError, TipState, dict(second_apex=(1, 1, -0.5, 2))),
            (ValueError, TipState, dict(second_apex=(1, 1, 0.5))),
            (ValueError, TipState, dict(debris=(1, 1, 0, 5, 0, 0))),
            (ValueError, tips.tip_kernel, dict(state=TipState(), pixel_size_nm=0,
                                               half_width_px=3)),
            (ValueError, tips.tip_kernel, dict(state=TipState(), pixel_size_nm=1,
                                               half_width_px=1.5)),
            (ValueError, tips.support_radius_nm, dict(state=TipState(), relief_nm=0)),
            (ValueError, tips.tip_schedule, dict(kind="worn")),
            (ValueError, tips.tip_schedule, dict(kind="clean", onset_line=5)),
            (ValueError, tips.tip_schedule, dict(kind="double_tip", onset_line=1024,
                                                 offset_nm=(1, 1, 1))),
            (ValueError, tips.tip_schedule, dict(kind="abrupt_fracture", onset_line=5)),
            (ValueError, tips.tip_schedule, dict(
                kind="gradual_blunting", onset_line=5, max_radius_nm=1,
                rate_nm_per_line=1)),
            (ValueError, tips.tip_schedule, dict(
                kind="debris_pickup", onset_line=5, offset_nm=(1, 1, 1),
                lobe_radii_nm=(5, 5), detach_line=5)),
            (TypeError, tips.tip_schedule, dict(kind="double_tip", onset_line=5)),
            (TypeError, tips.tip_schedule, dict(kind="clean", z_jump_nm=1)),
            (ValueError, tips.tip_schedule, dict(kind="debris_pickup", onset_line=2,
                                                 debris_shape_id="unknown")),
            (ValueError, tips.tip_schedule, dict(kind="debris_pickup", onset_line=2,
                                                 debris_shape_id="fork", detach_line=8)),
            (ValueError, tips.sample_tip_schedule, dict(kind="clean", seed=-1)),
            (ValueError, tips.sample_tip_schedule, dict(kind="clean", seed=True)),
            (ValueError, tips.sample_tip_schedule, dict(kind="worn", seed=1)),
        ]
        for error, function, kwargs in cases:
            with self.subTest(function=function.__name__, kwargs=kwargs):
                with self.assertRaises(error):
                    function(**kwargs)


def _broken(flag):
    """Return (attribute name, faulty replacement) for a --break-* flag."""
    if flag == "--break-catalog":
        catalog = dict(tips.DEBRIS_CATALOG)
        catalog["fork"] = catalog["comb"]
        return "DEBRIS_CATALOG", catalog
    if flag == "--break-session":
        original = tips.sample_tip_schedule

        def detach_on_final_row(*args, **kwargs):
            rows, meta = original(*args, **kwargs)
            rows[-1] = rows[0]
            return rows, meta

        return "sample_tip_schedule", detach_on_final_row
    if flag == "--break-onset":
        original = tips.tip_schedule
        return "tip_schedule", lambda kind, onset_line=-1, **kwargs: original(
            kind, onset_line - (onset_line > 0), **kwargs)
    if flag == "--break-orientation":
        original = tips.tip_kernel
        return "tip_kernel", lambda *args, **kwargs: original(*args, **kwargs).T
    original = tips.sample_tip_schedule
    return "sample_tip_schedule", lambda kind, *, seed, **kwargs: original(
        kind, seed=0, **kwargs)


if __name__ == "__main__":
    flags = [a for a in sys.argv if a in ("--break-catalog", "--break-session", "--break-onset", "--break-orientation",
                                          "--break-seed")]
    if flags:
        sys.argv.remove(flags[0])
        with patch.object(tips, *_broken(flags[0])):
            unittest.main()
    else:
        unittest.main()
