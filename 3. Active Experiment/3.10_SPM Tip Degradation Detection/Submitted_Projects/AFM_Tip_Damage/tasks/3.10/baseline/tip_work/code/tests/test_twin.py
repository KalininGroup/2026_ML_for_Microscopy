"""Run directly, with one optional --break-* flag, or via unittest discovery.

--break-debris     the twin drops off-axis cluster asperities
--break-line-rate  the twin uses 2 Hz for every scan
--break-rotation   the twin leaves T unrotated on a 90-degree scan
--break-dilation   the twin images with the reflected kernel T(-u, -v)
--break-causality  every line is imaged with the tip state of the next line
--break-seed       the scan ignores its noise seed

The grey_dilation comparison needs SciPy and is skipped without it.
"""

from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

try:
    from scipy.ndimage import grey_dilation
except ImportError:
    grey_dilation = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulator import surfaces, tips, twin
from simulator.tips import TipState

OFF = twin.NO_CONFOUNDERS
LOPSIDED = TipState(second_apex=(7, -3, 1.5, 2.0), debris=(-6, 5, 1.0, 8.0, 2.0, 30.0))


def formula(surface, kernels):
    """D-004 written out pixel by pixel, with one float64 kernel per row."""
    ny, nx = surface.shape
    h = kernels[0].shape[0] // 2
    image = np.full((ny, nx), -np.inf)
    for y in range(ny):
        for x in range(nx):
            for v in range(-h, h + 1):
                for u in range(-h, h + 1):
                    if 0 <= y - v < ny and 0 <= x - u < nx:
                        image[y, x] = max(image[y, x], surface[y - v, x - u]
                                          + kernels[y][v + h, u + h])
    return image.astype(np.float32)


def rough(shape, height, seed=0):
    return np.random.default_rng(seed).uniform(0, height, shape).astype(np.float32)


class DilationTests(unittest.TestCase):
    def test_matches_formula_with_tip_changing_mid_scan(self):
        surface = rough((20, 24), 6)
        schedule = tips.tip_schedule("double_tip", 8, n_lines=20, offset_nm=(3, -2, 0.5))
        kernels = [tips.tip_kernel(s, 1, 8).astype(np.float64) for s in schedule]
        expected = formula(surface, kernels)
        np.testing.assert_array_equal(
            twin.dilate_rows(surface, schedule, 1, half_width=8), expected)
        np.testing.assert_array_equal(twin.dilate_rows(surface, schedule, 1), expected)

    @unittest.skipUnless(grey_dilation, "SciPy is not installed")
    def test_constant_tip_equals_full_frame_grey_dilation(self):
        surface = surfaces.generate_surface("beads", seed=3, shape=(96, 128))
        for state in (TipState(), LOPSIDED):
            for pitch in (1, 5):
                with self.subTest(state=state, pitch=pitch):
                    h = tips.half_width_px([state], pitch, float(np.ptp(surface)))
                    kernel = tips.tip_kernel(state, pitch, h).astype(np.float64)
                    full = grey_dilation(surface.astype(np.float64), structure=kernel,
                                         mode="constant", cval=-np.inf)
                    np.testing.assert_array_equal(
                        twin.dilate_rows(surface, [state] * 96, pitch),
                        full.astype(np.float32))

    def test_spike_is_imaged_as_the_kernel(self):
        surface = np.zeros((41, 41), np.float32)
        surface[20, 20] = 30
        image = twin.dilate_rows(surface, [LOPSIDED] * 41, 1)
        kernel = tips.tip_kernel(LOPSIDED, 1, 20)
        np.testing.assert_array_equal(image, np.maximum(30 + kernel, 0))
        self.assertEqual(image[20 - 3, 20 + 7], 28.5)  # ghost at (+du, +dv)
        self.assertFalse(np.array_equal(image, image[::-1, ::-1]))

    def test_sampled_debris_repeats_the_same_asymmetric_imprint(self):
        # Two isolated, equally high objects let us read off the entire
        # above-substrate footprint, including the outermost contact.
        for pitch in (1, 5):
            with self.subTest(pitch=pitch):
                rows, meta = tips.sample_tip_schedule("debris_pickup", seed=11,
                                                       pixel_size_nm=pitch)
                active = rows[meta["onset_line"]]
                h = tips.half_width_px([active], pitch, 10)
                k = tips.tip_kernel(active, pitch, h)
                width = 2*h + 1
                surface = np.zeros((width, 2*width + 1), dtype=np.float32)
                surface[h, [h, width + 1 + h]] = 10
                scan = twin.simulate_scan(surface, [active]*width, pitch, seed=1,
                                          confounders=OFF)
                expected = np.maximum(0, k + 10)
                self.assertFalse(np.array_equal(expected, expected[::-1, ::-1]))
                for image in scan.values():
                    np.testing.assert_array_equal(image[:, :width], expected)
                    np.testing.assert_array_equal(image[:, -width:], expected)

    def test_tip_change_takes_effect_on_its_own_line(self):
        surface = rough((30, 40), 25, seed=1)
        post = TipState(radius_nm=20, plateau_radius_nm=6)
        schedule = tips.tip_schedule("abrupt_fracture", 12, n_lines=30, radius_nm=20,
                                     plateau_radius_nm=6)
        image = twin.dilate_rows(surface, schedule, 1)
        sharp = twin.dilate_rows(surface, [TipState()] * 30, 1)
        blunt = twin.dilate_rows(surface, [post] * 30, 1)
        np.testing.assert_array_equal(image[:12], sharp[:12])
        np.testing.assert_array_equal(image[12:], blunt[12:])
        self.assertTrue((blunt[12] > sharp[12]).any())

    def test_later_tip_states_do_not_reach_earlier_lines(self):
        surface = rough((30, 40), 25, seed=2)
        clean = tips.tip_schedule("clean", n_lines=30)
        broken = tips.tip_schedule("debris_pickup", 12, n_lines=30, offset_nm=(8, 3, 0.5),
                                   lobe_radii_nm=(15, 5), z_jump_nm=4)
        first = twin.simulate_scan(surface, clean, 1, seed=9)
        second = twin.simulate_scan(surface, broken, 1, seed=9)
        for name in first:
            with self.subTest(channel=name):
                np.testing.assert_array_equal(first[name][:12], second[name][:12])
                self.assertTrue((first[name][12:] != second[name][12:]).all())

    def test_kernel_sizing_is_exact_for_the_scene_relief(self):
        for kind in ("beads", "pores", "linear_fibers"):
            surface = surfaces.generate_surface(kind, seed=5, shape=(90, 110))
            for state in (TipState(), TipState(radius_nm=30), LOPSIDED):
                with self.subTest(kind=kind, state=state):
                    h = tips.half_width_px([state], 1, float(np.ptp(surface)))
                    np.testing.assert_array_equal(
                        twin.dilate_rows(surface, [state] * 90, 1),
                        twin.dilate_rows(surface, [state] * 90, 1, half_width=h + 12))

    def test_flat_surface_and_line_offsets(self):
        flat = np.full((16, 9), 2.5, np.float32)
        schedule = tips.tip_schedule("debris_pickup", 4, n_lines=16, offset_nm=(8, 3, 0.5),
                                     lobe_radii_nm=(15, 5), z_jump_nm=4, detach_line=10)
        np.testing.assert_array_equal(twin.dilate_rows(flat, schedule, 1), flat)
        scan = twin.simulate_scan(flat, schedule, 1, seed=0, confounders=OFF)
        np.testing.assert_array_equal(scan["ideal"][:, 0], [2.5] * 4 + [6.5] * 6 + [2.5] * 6)
        for name in ("height_trace", "height_retrace"):
            np.testing.assert_array_equal(scan[name], scan["ideal"])

    def test_frozen_grids(self):
        for pitch in (1, 5):
            with self.subTest(pitch=pitch):
                surface = surfaces.generate_surface("linear_fibers", seed=4,
                                                    pixel_size_nm=pitch)
                schedule = tips.sample_tip_schedule("double_tip", seed=4,
                                                    pixel_size_nm=pitch)[0]
                scan = twin.simulate_scan(surface, schedule, pitch, seed=4)
                self.assertEqual(set(scan), {"ideal", "height_trace", "height_retrace"})
                for image in scan.values():
                    self.assertEqual((image.shape, image.dtype),
                                     ((1024, 1024), np.float32))
                    self.assertTrue(np.isfinite(image).all())
                self.assertTrue((scan["ideal"] >= surface).all())


class ConfounderTests(unittest.TestCase):
    flat = np.zeros((64, 65), np.float32)
    nominal = [TipState()] * 64

    def scan(self, seed=0, **terms):
        return twin.simulate_scan(self.flat, self.nominal, 1, seed=seed,
                                  confounders=replace(OFF, **terms))

    def test_parachute_tails_follow_the_scan_direction(self):
        line = np.array([[0, 10, 10, 0, 0, 0, 0, 0, 3, 0]], float)
        np.testing.assert_array_equal(twin._parachute(line, 2, 0),
                                      [[0, 10, 10, 8, 6, 4, 2, 0, 3, 1]])
        np.testing.assert_array_equal(twin._parachute(line, 2, 1),
                                      [[8, 10, 10, 0, 0, 0, 0, 1, 3, 0]])
        np.testing.assert_array_equal(twin._parachute(line, 0, 0), line)

    def test_parachute_separates_trace_and_retrace(self):
        surface = surfaces.generate_surface("grating", seed=2, shape=(8, 400))
        scan = twin.simulate_scan(surface, [TipState()] * 8, 1, seed=0,
                                  line_rate_hz=2, confounders=replace(OFF, parachute_nm_per_px=1.0))
        trace, retrace, ideal = (scan[k] for k in ("height_trace", "height_retrace",
                                                   "ideal"))
        self.assertTrue((trace >= ideal).all() and (retrace >= ideal).all())
        falling = np.diff(ideal[0]) < -1.5  # ideal descents steeper than the limit
        self.assertGreater(falling.sum(), 4)
        self.assertTrue((np.diff(trace[0])[falling] > -1.001).all())
        self.assertGreater((trace - ideal).max(), 5)
        self.assertFalse(np.array_equal(trace, retrace))
        mirrored = twin.simulate_scan(surface[:, ::-1], [TipState()] * 8, 1, seed=0,
                                      line_rate_hz=2, confounders=replace(OFF, parachute_nm_per_px=1.0))
        np.testing.assert_array_equal(retrace, mirrored["height_trace"][:, ::-1])

    def test_rate_controls_trace_and_retrace_edge_tails(self):
        # A narrow probe keeps this rectangle's contact image exact at both pitches.
        surface = np.zeros((4, 50), np.float32)
        surface[:, 20:30] = 20
        rows = [TipState(radius_nm=0.001, profile="paraboloid")] * 4
        c = replace(OFF, parachute_nm_per_px=2)

        def tails(pitch, **acquisition):
            scan = twin.simulate_scan(surface, rows, pitch, seed=17, confounders=c,
                                      **acquisition)
            np.testing.assert_array_equal(scan["ideal"], surface)
            np.testing.assert_array_equal(scan["height_trace"][0, 30:],
                                          scan["height_retrace"][0, 19::-1])
            return scan["height_trace"][0, 30:]

        for pitch in (1, 5):
            for rate in (1, 2, 2.5):
                expected = np.maximum(20 - (4/rate)*np.arange(1, 21), 0)
                np.testing.assert_allclose(tails(pitch, line_rate_hz=rate), expected, atol=1e-6)
        np.testing.assert_array_equal(tails(5), tails(5, line_rate_hz=1))
        rate = twin.sample_line_rate_hz(17, 1)
        np.testing.assert_array_equal(tails(1), tails(1, line_rate_hz=rate))
        self.assertLess(np.count_nonzero(tails(5)), np.count_nonzero(tails(1)))

    def test_seeded_line_rate_presets(self):
        rates = [twin.sample_line_rate_hz(i, 1) for i in range(40)]
        self.assertTrue(all(1.5 <= rate <= 2.5 for rate in rates))
        self.assertGreater(len(set(rates)), 1)
        self.assertEqual(rates[4], twin.sample_line_rate_hz(4, 1))
        self.assertEqual({twin.sample_line_rate_hz(i, 5) for i in range(40)}, {1})

    def test_drift_runs_in_acquisition_time(self):
        scan = self.scan(drift_nm_per_line=0.5)
        rows = np.arange(64)
        np.testing.assert_allclose(scan["height_trace"][:, 0], 0.5 * rows)
        np.testing.assert_allclose(scan["height_retrace"][:, -1], 0.5 * (rows + 0.5))
        np.testing.assert_allclose(scan["height_retrace"][:, 0],
                                   0.5 * (rows + 0.5 + 64 / 130), rtol=1e-6)
        settle = self.scan(drift_settle_nm=4, drift_settle_lines=10)["height_trace"]
        np.testing.assert_allclose(settle[:, 0], 4 * (1 - np.exp(-rows / 10)), rtol=1e-6)

    def test_tilt_and_bow_geometry(self):
        for name in ("height_trace", "height_retrace"):
            image = self.scan(tilt_x_nm=1, bow_x_nm=2)[name]
            np.testing.assert_array_equal(image[:, [0, 32, 64]], [[1, 0, 3]] * 64)
            image = self.scan(tilt_y_nm=-1, bow_y_nm=0.5)[name]
            np.testing.assert_allclose(image[[0, -1]], [[1.5] * 65, [-0.5] * 65])

    def test_line_noise_is_one_correlated_offset_per_line(self):
        scan = self.scan(line_noise_nm=0.3)
        offsets = np.stack([scan["height_trace"][:, 0], scan["height_retrace"][:, 0]], 1)
        for k, name in enumerate(("height_trace", "height_retrace")):
            np.testing.assert_array_equal(scan[name], np.broadcast_to(
                offsets[:, k, None], scan[name].shape))
        series = offsets.ravel().astype(float)  # time order
        self.assertAlmostEqual(series.std(), 0.3, places=5)
        self.assertGreater(np.corrcoef(series[:-1], series[1:])[0, 1], 0.3)

    def test_sensor_noise_is_independent_per_pixel(self):
        scan = self.scan(sensor_noise_nm=0.2)
        trace, retrace = scan["height_trace"], scan["height_retrace"]
        for image in (trace, retrace):
            self.assertAlmostEqual(float(image.std()), 0.2, delta=0.01)
            self.assertLess(abs(np.corrcoef(image[:, :-1].ravel(),
                                            image[:, 1:].ravel())[0, 1]), 0.05)
        self.assertLess(abs(np.corrcoef(trace.ravel(), retrace.ravel())[0, 1]), 0.05)

    def test_seed_replay_and_variation(self):
        surface = rough((24, 32), 20)
        schedule = [TipState()] * 24
        first = twin.simulate_scan(surface, schedule, 1, seed=12)
        second = twin.simulate_scan(surface, schedule, 1, seed=13)
        replay = twin.simulate_scan(surface, schedule, 1, seed=12)
        for name in ("height_trace", "height_retrace"):
            with self.subTest(channel=name):
                np.testing.assert_array_equal(replay[name], first[name])
                self.assertFalse(np.array_equal(first[name], second[name]),
                                 "seed change had no effect")
        np.testing.assert_array_equal(first["ideal"], second["ideal"])

    def test_sampled_confounders(self):
        drawn = [twin.sample_confounders(seed) for seed in range(40)]
        self.assertEqual(twin.sample_confounders(7), drawn[7])
        self.assertEqual(len(set(drawn)), 40)
        for c in drawn:
            self.assertEqual(twin.Confounders(**json.loads(json.dumps(asdict(c)))), c)
            self.assertTrue(2 <= c.parachute_nm_per_px <= 8)
            self.assertTrue(0 < c.sensor_noise_nm and 0 < c.line_noise_nm)


class PerpendicularScanTests(unittest.TestCase):
    def test_x_directed_double_tip_shifts_to_y_prime_not_x_prime(self):
        # Rectangular lab surface (ny=51, nx=61) with a spike at (y=25, x=20).
        surface = np.zeros((51, 61), np.float32)
        surface[25, 20] = 30.0
        tip_x = TipState(second_apex=(10.0, 0.0, 1.0, 2.0))

        scan0 = twin.simulate_scan(surface, [tip_x] * 51, 1.0, seed=3,
                                   confounders=OFF, scan_angle_deg=0)
        scan90 = twin.rescan_perpendicular(surface, tip_x, 1.0, seed=3,
                                           confounders=OFF)
        direct90 = twin.simulate_scan(surface, [tip_x] * 61, 1.0, seed=3,
                                      confounders=OFF, scan_angle_deg=90)

        self.assertEqual(set(scan90), {"ideal", "height_trace", "height_retrace"})
        self.assertEqual(scan90["ideal"].shape, (61, 51))
        for name in scan90:
            np.testing.assert_array_equal(scan90[name], direct90[name])

        # 0 deg: ghost at (+10 along X, 0 along Y), absent along Y.
        img0 = scan0["ideal"]
        self.assertEqual(img0[25, 20], 30.0)
        self.assertEqual(img0[25, 30], 29.0)
        self.assertEqual(img0[15, 20], 0.0)
        self.assertEqual(img0[35, 20], 0.0)

        # 90 deg: lab (y=25, x=20) maps to (y'=40, x'=25). Ghost shifts strictly
        # to -Y' at (30, 25), with zero ghost along the new fast-scan X' axis.
        img90 = scan90["ideal"]
        self.assertEqual(img90[40, 25], 30.0)
        self.assertEqual(img90[30, 25], 29.0)
        self.assertEqual(img90[40, 35], 0.0)
        self.assertEqual(img90[40, 15], 0.0)
        np.testing.assert_array_equal(np.rot90(img90, -1), img0)

    def test_x_elongated_debris_shifts_orientation_to_y_prime(self):
        # Catalog tapered_cluster is elongated along lab +X; rotating by 90 deg
        # must shift its long axis from columns (X) to rows (Y') bit-for-bit.
        debris_tip = tips.tip_schedule(
            "debris_pickup", 0, n_lines=1, debris_shape_id="tapered_cluster"
        )[0]
        for pitch in (1.0, 5.0):
            with self.subTest(pitch=pitch):
                h = tips.half_width_px([debris_tip], pitch, 12.0)
                side = 2 * h + 1
                surface = np.zeros((side, side), np.float32)
                surface[h, h] = 12.0
                scan0 = twin.simulate_scan(surface, [debris_tip] * side, pitch,
                                           seed=4, confounders=OFF)
                scan90 = twin.rescan_perpendicular(surface, debris_tip, pitch,
                                                   seed=4, confounders=OFF)
                img0, img90 = scan0["ideal"], scan90["ideal"]
                np.testing.assert_array_equal(np.rot90(img90, -1), img0)
                self.assertFalse(np.array_equal(img90, img90[::-1, ::-1]))

                ys0, xs0 = np.nonzero(img0 > 0)
                ys90, xs90 = np.nonzero(img90 > 0)
                span_y0, span_x0 = int(np.ptp(ys0)), int(np.ptp(xs0))
                span_y90, span_x90 = int(np.ptp(ys90)), int(np.ptp(xs90))
                self.assertGreater(span_x0, span_y0)
                self.assertEqual(span_y90, span_x0)
                self.assertEqual(span_x90, span_y0)
                self.assertGreater(span_y90, span_x90)

    def test_parachuting_separates_from_x_tip_artifact_on_90_deg_rescan(self):
        # A spike with an X-directed ghost and active feedback parachuting:
        # at 0 deg both extend along +X; at 90 deg the ghost shifts to -Y'
        # while trace/retrace parachuting stays on the new fast-scan +/-X' axis.
        surface = np.zeros((51, 51), np.float32)
        surface[25, 25] = 20.0
        tip_x = TipState(radius_nm=0.001, profile="paraboloid",
                         second_apex=(12.0, 0.0, 1.0, 0.001))
        feedback = replace(OFF, parachute_nm_per_px=2.0)

        scan0 = twin.simulate_scan(surface, [tip_x] * 51, 1.0, seed=2,
                                   confounders=feedback, line_rate_hz=2.0)
        scan90 = twin.rescan_perpendicular(surface, tip_x, 1.0, seed=2,
                                           confounders=feedback, line_rate_hz=2.0)

        # At 0 deg, ghost (25, 37) and trace tail (25, 26..34) both lie on row 25.
        self.assertEqual(scan0["ideal"][25, 37], 19.0)
        self.assertAlmostEqual(float(scan0["height_trace"][25, 26]), 18.0, places=5)
        self.assertEqual(float(scan0["height_trace"][26, 25]), 0.0)

        # At 90 deg, spike stays at (25, 25); ghost moves to (13, 25) along -Y',
        # while trace parachuting runs along +X' (25, 26..) and retrace along -X'.
        self.assertEqual(scan90["ideal"][13, 25], 19.0)
        self.assertEqual(scan90["ideal"][25, 37], 0.0)
        self.assertAlmostEqual(float(scan90["height_trace"][25, 26]), 18.0, places=5)
        self.assertAlmostEqual(float(scan90["height_retrace"][25, 24]), 18.0, places=5)
        self.assertEqual(float(scan90["height_trace"][26, 25]), 0.0)

    def test_confounders_follow_new_fast_and_slow_axes(self):
        # Horizontal ridge (step along lab Y, flat along lab X): zero parachuting
        # at 0 deg, full mirror-symmetric parachuting along +/-X' at 90 deg.
        ridge = np.zeros((40, 8), np.float32)
        ridge[15:25, :] = 20.0
        narrow = TipState(radius_nm=0.001, profile="paraboloid")
        feedback = replace(OFF, parachute_nm_per_px=2.0)
        scan0 = twin.simulate_scan(ridge, [narrow] * 40, 1.0, seed=1,
                                   confounders=feedback, line_rate_hz=2.0)
        scan90 = twin.rescan_perpendicular(ridge, narrow, 1.0, seed=1,
                                           confounders=feedback, line_rate_hz=2.0)
        np.testing.assert_array_equal(scan0["height_trace"], scan0["ideal"])
        np.testing.assert_array_equal(scan0["height_retrace"], scan0["ideal"])
        expected_tail = np.maximum(20.0 - 2.0 * np.arange(1, 16), 0.0)
        np.testing.assert_allclose(scan90["height_trace"][0, 25:], expected_tail, atol=1e-6)
        np.testing.assert_allclose(scan90["height_retrace"][0, 14::-1], expected_tail, atol=1e-6)

        # 1/f line offsets and height drift on a rectangular (32, 48) flat surface
        # run along the 48 new rows (Y') and 32 new columns (X').
        flat = np.zeros((32, 48), np.float32)
        line_scan = twin.rescan_perpendicular(
            flat, TipState(), 1.0, seed=5, confounders=replace(OFF, line_noise_nm=0.4)
        )
        self.assertEqual(line_scan["height_trace"].shape, (48, 32))
        offsets = np.stack([line_scan["height_trace"][:, 0],
                            line_scan["height_retrace"][:, 0]], 1)
        for k, name in enumerate(("height_trace", "height_retrace")):
            np.testing.assert_array_equal(
                line_scan[name], np.broadcast_to(offsets[:, k, None], (48, 32))
            )
        series = offsets.ravel().astype(float)
        self.assertGreater(np.corrcoef(series[:-1], series[1:])[0, 1], 0.3)

        drift_scan = twin.rescan_perpendicular(
            flat, TipState(), 1.0, seed=5, confounders=replace(OFF, drift_nm_per_line=0.5)
        )
        rows90 = np.arange(48)
        np.testing.assert_allclose(drift_scan["height_trace"][:, 0], 0.5 * rows90)
        np.testing.assert_allclose(drift_scan["height_retrace"][:, -1], 0.5 * (rows90 + 0.5))

    def test_rescan_perpendicular_holds_session_tip_at_after_line_and_end(self):
        surface = surfaces.generate_surface("beads", seed=9, shape=(64, 48))
        schedule, meta = tips.sample_tip_schedule("gradual_blunting", seed=9, n_lines=64)
        mid = min(meta["onset_line"] + 10, 63)
        rescan_mid = twin.rescan_perpendicular(
            surface, schedule, 1.0, seed=8, after_line=mid, confounders=OFF
        )
        expected_mid = twin.simulate_scan(
            surface, tips.hold_tip_state(schedule[mid], 48), 1.0, seed=8,
            confounders=OFF, scan_angle_deg=90
        )
        rescan_end = twin.rescan_perpendicular(
            surface, schedule, 1.0, seed=8, confounders=OFF
        )
        expected_end = twin.simulate_scan(
            surface, tips.hold_tip_state(schedule[-1], 48), 1.0, seed=8,
            confounders=OFF, scan_angle_deg=90
        )
        for name in rescan_mid:
            np.testing.assert_array_equal(rescan_mid[name], expected_mid[name])
            np.testing.assert_array_equal(rescan_end[name], expected_end[name])


class InvalidInputTests(unittest.TestCase):
    def test_invalid_inputs(self):
        flat, rows = np.zeros((4, 5)), [TipState()] * 4
        bad = flat.copy()
        bad[0, 0] = np.nan
        cases = [
            (twin.dilate_rows, (bad, rows, 1), {}),
            (twin.dilate_rows, (flat[0], rows, 1), {}),
            (twin.dilate_rows, (flat, rows[:3], 1), {}),
            (twin.dilate_rows, (flat, rows, 1), {"half_width": -1}),
            (twin.dilate_rows, (flat, rows, 1), {"half_width": 2.5}),
            *((twin.dilate_rows, (flat, rows, 1), {"scan_angle_deg": angle})
              for angle in (45, -90, 180, True, False, np.nan, "90")),
            (twin.dilate_rows, (flat, rows, 1), {"scan_angle_deg": 90}),
            (twin.simulate_scan, (flat, rows, 1), {"seed": -1}),
            (twin.simulate_scan, (flat, rows, 1), {"seed": 0.5}),
            *((twin.simulate_scan, (flat, rows, 1), {"seed": 0, "line_rate_hz": rate})
              for rate in (0, -1, True, np.inf, np.nan)),
            *((twin.simulate_scan, (flat, rows, 1), {"seed": 0, "scan_angle_deg": angle})
              for angle in (45, -90, 180, True, np.nan)),
            (twin.rescan_perpendicular, (bad, TipState(), 1), {"seed": 0}),
            (twin.rescan_perpendicular, (flat, TipState(), 1), {"seed": 0, "after_line": 0}),
            (twin.rescan_perpendicular, (flat, [], 1), {"seed": 0}),
            *((twin.rescan_perpendicular, (flat, rows, 1), {"seed": 0, "after_line": idx})
              for idx in (-1, 4, True, 1.5)),
            (twin.sample_confounders, (True,), {}),
            (twin.Confounders, (), {"sensor_noise_nm": -1}),
            (twin.Confounders, (), {"parachute_nm_per_px": -1}),
            (twin.Confounders, (), {"drift_settle_lines": 0}),
            (twin.Confounders, (), {"bow_x_nm": np.inf}),
        ]
        for function, args, kwargs in cases:
            with self.subTest(function=function.__name__, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    function(*args, **kwargs)


def _broken(flag):
    """Return (attribute name, faulty replacement) for a --break-* flag."""
    if flag == "--break-debris":
        original = twin.tip_kernel
        return "tip_kernel", lambda state, *args: original(replace(state, debris_cluster=()), *args)
    if flag == "--break-line-rate":
        original = twin.simulate_scan
        return "simulate_scan", lambda *args, line_rate_hz=None, **kwargs: original(
            *args, line_rate_hz=2, **kwargs)
    if flag == "--break-rotation":
        return "_orient_kernel", lambda kernel, scan_angle_deg: kernel
    if flag == "--break-dilation":
        original = twin.tip_kernel
        return "tip_kernel", lambda *args: original(*args)[::-1, ::-1]
    if flag == "--break-causality":
        original = twin.dilate_rows
        return "dilate_rows", lambda surface, schedule, *args, **kwargs: original(
            surface, list(schedule[1:]) + list(schedule[-1:]), *args, **kwargs)
    original = twin.simulate_scan
    return "simulate_scan", lambda *args, seed, **kwargs: original(
        *args, seed=0, **kwargs)


if __name__ == "__main__":
    flags = [a for a in sys.argv if a in ("--break-dilation", "--break-causality", "--break-debris",
                                          "--break-line-rate", "--break-rotation", "--break-seed")]
    if flags:
        sys.argv.remove(flags[0])
        with patch.object(twin, *_broken(flags[0])):
            unittest.main()
    else:
        unittest.main()
