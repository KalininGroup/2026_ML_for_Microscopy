"""Regression and adversarial tests for PulseMap, run by unittest discover."""

import unittest
from dataclasses import replace
import numpy as np
from scipy.integrate import quad
from pulsemap import study as st, design as de, validation as qa
from pulsemap.disk import Membrane, implicit_axis
from pulsemap.optics import Spot, point_green, stack

CFG = st.Config()


class OpticsAndCalibration(unittest.TestCase):
    def test_constant_width_swap_and_normalization(self):
        spot = Spot()
        self.assertAlmostEqual(
            spot.overlap(), replace(spot, wx=spot.wy, wy=spot.wx).overlap(), places=12
        )
        circ = Spot(wx=3.7e-6)
        self.assertAlmostEqual(
            circ.overlap(), -np.expm1(-2 * (circ.R / circ.wx) ** 2), places=13
        )
        self.assertAlmostEqual(stack(0.06), 0.107)
        self.assertAlmostEqual(stack(0.023), 0.07185)
        self.assertRaises(ValueError, stack, 2.0)
        self.assertRaises(ValueError, Spot, wx=-3.0)

    def test_uniform_limit(self):
        spot = Spot(wx=0.1, wy=0.1)
        for radius in [0.0, 0.4, 0.5, 0.89, 1.0]:
            self.assertAlmostEqual(
                spot.shape(radius), (1 - radius**2) / (4 * np.pi), places=10
            )
        self.assertAlmostEqual(spot.shape("mean"), 1 / (8 * np.pi), places=10)

    def test_2d_green(self):
        """Angular mean of independent point solutions recovers the ring average."""
        for dx in [0.0, 0.625e-6]:
            b = Spot(dx=dx)
            r = 0.6
            pts = [
                point_green(b, r * np.cos(a), r * np.sin(a), n=40)
                for a in 2 * np.pi * np.arange(20) / 20
            ]
            self.assertAlmostEqual(np.mean(pts), b.shape(r), places=9)
            self.assertAlmostEqual(point_green(b, 0.0), b.shape(0.0), places=10)

    def test_reject_signed_fit(self):
        self.assertLess(st.edge_for(k=20), 0)
        self.assertLess(st.edge_for(k=59, obs=0.0), 0)
        self.assertGreater(st.edge_for(k=59, obs=0.0, a=0.05), 0)
        self.assertGreater(st.edge_for(k=20, delivery=0.5), 0)
        self.assertRaises(ValueError, st.setup, CFG, "mose2", st.Transfer(anchor_k=20))
        self.assertRaises(ValueError, Membrane, 1.0, 1.0, -1.0)
        self.assertRaises(ValueError, Membrane, 1.0, 1.0, 0.0, 1.0)
        self.assertRaises(ValueError, Membrane, -1.0, 1.0)
        self.assertTrue(
            st.cw_forward().compatible.equals(st.cw_forward().fitted_FV_K_mW.notna())
        )

    def test_thermometer(self):
        tab = st.calibration()
        self.assertEqual(len(tab), 7)
        self.assertAlmostEqual(st.SLOPE, 16.64983560673286)
        self.assertTrue(
            np.allclose(tab.root_K, tab.inferred_bare_cw_temperature_K, rtol=1e-10)
        )
        self.assertLess(st.eels_mixing().difference_K.abs().max(), 0.4)

    def test_common_scale(self):
        for eta in (0.7, 0.8, 1.0):
            a = st.Transfer(delivery_cw=eta, delivery_pulse=eta)
            d, p = st.setup(replace(CFG, rings=320), "mose2", a)
            y = d.observe(d.steady(p))
            target = st.SLOPE * CFG.power_mW * stack(0.06) / 0.06
            # The CW calibration uses a continuum Green function. Verify the
            # identity analytically and check that the FV bias scales as dr^2.
            exact = p * (d.m.edge + d.spot.shape("mean") / d.m.sheet)
            self.assertAlmostEqual(exact / target, 1.0, places=12)
            fine, q = st.setup(replace(CFG, rings=640), "mose2", a)
            refined = fine.observe(fine.steady(q))["mean"]
            self.assertAlmostEqual(
                (y["mean"] - target) / (refined - target), 4.0, places=4
            )
            self.assertAlmostEqual(refined / target, 1.0, places=5)
            self.assertAlmostEqual(
                (4 * refined - y["mean"]) / (3 * target), 1.0, places=9
            )
            self.assertAlmostEqual(y["gradient"] / eta, 318.07, delta=0.02)


class Solver(unittest.TestCase):
    def test_checks(self):
        tests = qa.checks(CFG)
        self.assertTrue(tests.passed.all(), str(tests[~tests.passed]))

    def test_convergence(self):
        a, b = qa.mesh_test(CFG), qa.time_test(CFG)
        self.assertLess(a[a.rings == 80].filter(like="rel_pct").max().max(), 0.01)
        self.assertLess(b.filter(like="rel_pct").iloc[-1].max(), 0.2)
        self.assertTrue((b.energy_rel < 1e-8).all())

    def test_timing(self):
        d, p = st.setup(CFG, "mose2")
        w = 300e-6
        t = np.r_[0, np.geomspace(1e-11, w, 300), w + np.geomspace(1e-11, 0.005, 300)]
        y = d.response(t, w, p)
        self.assertTrue(np.all(np.diff(y[:301], axis=0) >= -1e-7))
        self.assertTrue(np.all(y >= -1e-8))
        self.assertAlmostEqual(d.observe(y[300])["gradient"], 318.07737, places=4)
        self.assertLess(np.abs(y[-1]).max(), 1e-6)
        self.assertRaises(ValueError, d.response, [-1.0], w, p)
        self.assertRaises(ValueError, d.backward, [0.0, 1e-3], w, p)

    def test_external_heating(self):
        for edge in ["static", "dynamic"]:
            m = st.Transfer(eta_pulse=1.0, eta_cw=1.0)
            d, p = st.setup(CFG, "mose2", m, boundary=edge)
            y = d.steady(p)
            self.assertAlmostEqual(d.edge_rise(y, p), 2 * d.m.edge * p, places=8)
            self.assertAlmostEqual(d.losses(y, p), 2 * p, places=10)
            v = d.response([0.01], 0.01, p)[0]
            self.assertTrue(np.allclose(y, v))
            w = 300e-6
            t = implicit_axis(w, 0.0001, 30)
            s, b = d.backward(t, w, p)
            self.assertLess(np.max(abs(b["residual_J"])) / b["input_J"][-1], 1e-8)

    def test_nonlinear_steady(self):
        """Check exact Kirchhoff steady state with changing capacity and sheet k."""
        d, p = st.setup(replace(CFG, rings=32), "mose2", boundary="fixed")
        t = np.r_[0.0, np.geomspace(1e-12, 1e-5, 200)]
        for exp in [0.0, 0.5, 1.0]:
            z, b = d.backward(t, t[-1], p, exp, 0.05)
            u = d.steady(p) / 298
            expected = 298 * (
                np.expm1(u) if exp == 1 else (1 + (1 - exp) * u) ** (1 / (1 - exp)) - 1
            )
            np.testing.assert_allclose(z[-1], expected, rtol=1e-7)
            self.assertLess(max(abs(b["residual_J"])) / b["input_J"][-1], 1e-8)

    def test_storage_and_sheet_separation(self):
        d, p = st.setup(CFG, "mose2")
        e, q = st.setup(CFG, "mose2", st.Transfer(k_film=43))
        self.assertEqual(p, q)
        self.assertAlmostEqual(d.m.capacity, e.m.capacity)
        self.assertLess(
            e.observe(e.steady(p))["gradient"], d.observe(d.steady(p))["gradient"]
        )
        self.assertTrue(np.isclose(d.m.edge * d.m.reservoir, CFG.tau_us * 1e-6))
        self.assertLess(d.capacity[:-1].sum(), 2e-14)
        self.assertGreater(d.m.reservoir, 1e-10)


class ExperimentalDesign(unittest.TestCase):
    def test_limits(self):
        t = de.decision_limits(CFG)
        self.assertAlmostEqual(t.support_max_tau_us.iloc[1], 140.01, places=2)
        self.assertAlmostEqual(
            t.one_node_max_tau_us.iloc[1], -300 / np.log(0.05), places=6
        )
        self.assertTrue(np.all(t.support_max_tau_us > t.one_node_max_tau_us))

    def test_information(self):
        f = de.experiment(CFG)
        self.assertEqual(
            f.groupby("n_middle").head(1).middle_us.tolist(), ["100", "50 + 500"]
        )
        self.assertAlmostEqual(de.fisher([1.0, 10000.0], 100.0, 116.0), 0.0, places=10)
        self.assertAlmostEqual(
            de.fisher([1.0, 100.0, 1e4], 100.0, 116.0, 10)
            / de.fisher([1.0, 100.0, 1e4], 100.0, 116.0, 20),
            4.0,
        )

    def test_sampling(self):
        c = replace(CFG, samples=32, rings=30)
        x = de.ensemble(c)
        self.assertTrue(x.equals(de.ensemble(c)))
        self.assertTrue((x.edge_MK_W > 0).all())
        self.assertTrue((x.rise_ratio <= 1 + 1e-12).all())
        self.assertTrue((x.centre_short_K > x.mean_short_K).all())
        self.assertTrue((x.mean_short_K > x.edge_short_K).all())
        # Pulse ordering works in reverse as well.
        r = de.ensemble(replace(c, short_us=20000))
        self.assertTrue((r.rise_ratio >= 1 - 1e-10).all())

    def test_exposure(self):
        a, b = de.exposure(CFG), de.exposure(CFG, n=960)
        np.testing.assert_allclose(
            a.area_rate_integral_s, b.area_rate_integral_s, rtol=0.0002, atol=0.0
        )
        d, p = st.setup(CFG, "mose2")
        fun, ss = de.modal_readout(d, p)
        w = 300e-6
        integral = sum(
            quad(lambda t: fun(t, w), u, v, epsabs=1e-13)[0]
            for u, v in [(0, 1e-6), (1e-6, w), (w, w + 1e-6), (w + 1e-6, w + 0.005)]
        )
        self.assertAlmostEqual(integral / (ss * w), 1.0, places=8)
        self.assertTrue(np.all(a.heterogeneity_factor > 1.0))
        on, tail = de.dwell(d, p, w, 0.9 * ss)
        self.assertAlmostEqual(fun(w - on, w) / ss, 0.9, places=6)
        self.assertAlmostEqual(fun(w + tail, w) / ss, 0.9, places=6)


class StressTests(unittest.TestCase):
    def test_alternate_fit(self):
        tab = qa.alternate_calibration()
        self.assertTrue((tab.min_mean_k > 20.0).all())
        self.assertTrue((tab.min_centre_k > 59.0).all())

    def test_capacity_scale(self):
        t = qa.physical_limits(CFG).iloc[0]
        self.assertLess(t.radiation_over_power, 0.002)
        self.assertGreater(t.Se_rich_capacity_fJ_K, 12.64)
        self.assertLess(t.Se_rich_film_ns, 50.0)
        self.assertLess(abs(t.Se_rich_mean_shift_K), 0.01)

    def test_fast_measurement(self):
        z = de.hypothesis_separation(CFG)
        fast = de.hypothesis_separation(CFG, fast=True)
        self.assertEqual(
            z.loc[z.min_projected_separation_sigma.idxmax(), "readout_us"], 1.0
        )
        self.assertGreater(z.iloc[0].min_projected_separation_sigma, 10.0)
        self.assertLess(fast.iloc[0].min_projected_separation_sigma, 2.0)
        self.assertTrue(
            (
                fast.min_projected_separation_sigma
                <= z.min_projected_separation_sigma + 1e-10
            ).all()
        )


class Instrument(unittest.TestCase):
    def test_gate_against_independent_quadrature(self):
        d, p = st.setup(CFG, "mose2")
        w = 300e-6
        f, ss = de.modal_readout(d, p)
        # Integrate the step response twice, over turn-on and detector integration.
        for ramp, gate in ((0, 0), (30e-6, 0), (0, 100e-6), (100e-6, 100e-6)):
            calc = de.filtered_rise(d, p, w, ramp, gate)
            value = quad(
                lambda u: quad(lambda v: f(w - u * ramp - v * gate, w), 0, 1)[0], 0, 1
            )[0]
            self.assertAlmostEqual(calc, value, places=9)
            self.assertTrue(0 < calc < ss)
        self.assertRaises(ValueError, de.filtered_rise, d, p, w, 180e-6, 180e-6)

    def test_integrated_fisher_derivative(self):
        ends = np.array([31.0, 75.0, 500.0, 10000.0])
        for tau in [30.0, 100.0, 1000.0]:

            def response(logtime):
                return np.array(
                    [
                        quad(
                            lambda x: 1 - np.exp(-(t - 30 * x) / np.exp(logtime)), 0, 1
                        )[0]
                        for t in ends
                    ]
                )

            y = np.log(tau)
            epsilon = 1e-5
            der = (response(y + epsilon) - response(y - epsilon)) / (2 * epsilon)
            q, _ = np.linalg.qr(np.column_stack([np.ones(4), response(y)]))
            fi = np.linalg.norm(der - q @ (q.T @ der)) ** 2
            self.assertAlmostEqual(de.fisher(ends, tau, 1.0, 1.0, 30.0), fi, places=9)

    def test_gate_information_and_decision(self):
        scores = []
        for gate in (0, 30, 100):
            design = de.experiment(CFG, earliest=gate + 1, gate=gate)
            row = design[design.n_middle == 2].iloc[0]
            times = [row.first_us, *map(float, row.middle_us.split(" + ")), row.last_us]
            self.assertTrue(np.all(np.diff(times) >= gate))
            scores.append(row.min_information)
        self.assertTrue(scores[0] > scores[1] > scores[2])
        r = de.measurement_stress(CFG).query("tau_us==100 and ramp_us==100")
        self.assertGreater(r.iloc[0].apparent_fraction, 0.95)
        self.assertLess(r.iloc[1].apparent_fraction, 0.95)
        self.assertAlmostEqual(r.iloc[0].true_mean_K, r.iloc[1].true_mean_K)


class EdgeCases(unittest.TestCase):
    def test_invalid_inputs(self):
        for k in (0, -1, np.nan):
            self.assertRaises(ValueError, st.edge_for, k=k)
        for a in (np.nan, 1.1):
            self.assertRaises(ValueError, st.edge_for, a=a)
            self.assertRaises(ValueError, stack, a)
        self.assertRaises(
            ValueError, st.setup, CFG, "mose2", st.Transfer(k_mo=-1, k_film=43)
        )

    def test_zero_signal_plot(self):
        import warnings
        from pulsemap import figures as fig

        c = replace(CFG, power_mW=0.0, samples=8)
        row = de.experiment(c)
        self.assertTrue((row.min_information == 0).all())
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            s = fig.selection_map(c, de.selection(c), row)
            self.assertIn("No thermal signal", s.axes[1].texts[0].get_text())
            x = fig.pairs(c, de.ensemble(c), st.required(c)[0])
            self.assertIn("undefined", x.axes[1].texts[0].get_text())


class NonlinearCalibration(unittest.TestCase):
    def test_limit_geometry_and_folds(self):
        a, b = qa.cw_laws(n=24)
        refined, _ = qa.cw_laws(n=48)
        np.testing.assert_allclose(a.min_slope_K_mW, refined.min_slope_K_mW, rtol=2e-12)
        constant = a.query("exponent==0 and probe=='mean' and k_ref_W_mK==59").iloc[0]
        self.assertAlmostEqual(constant.edge_MK_W * 1e6, st.edge_for(), places=6)
        fits = a.dropna(subset=["edge_MK_W"])
        self.assertTrue((fits.edge_MK_W >= 0).all())
        np.testing.assert_allclose(fits.matched_slope_K_mW, st.SLOPE, rtol=1e-11)
        self.assertTrue((a[a.k_ref_W_mK == 20].min_slope_K_mW > st.SLOPE).all())
        self.assertTrue(a[a.passive_folds < 6].held_out_rms_K.isna().all())
        self.assertEqual(len(b), 72)
        self.assertEqual(len(fits), 4)

    def test_vs_independent_transient(self):
        # Integrate the nonlinear disk to equilibrium at a nonzero CW power.
        # This shares neither the inverse transform nor the quadrature grid.
        from pulsemap.disk import Disk

        rows, points = qa.cw_laws()
        power = 0.0092 * st.MO_ABS * st.BEAM.overlap()
        t = implicit_axis(0.002, 30e-6, 32)
        t = t[t <= 0.002]
        for q in rows.dropna(subset=["edge_MK_W"]).itertuples():
            rb = q.edge_MK_W * 1e6
            k77 = q.k_ref_W_mK * (q.T_ref_K / 77.0) ** q.exponent
            d = Disk(
                Membrane(k77 * st.D_MO, st.areal_capacity("mose2"), rb, 30e-6 / rb),
                n=160,
            )
            field, bal = d.backward(t, 0.002, power, exponent=q.exponent, bath=77.0)
            target = (
                points[
                    (points.probe == q.probe)
                    & (points.k_ref_W_mK == q.k_ref_W_mK)
                    & (points.exponent == q.exponent)
                    & (points.power_mW == 9.2)
                ]
                .iloc[0]
                .matched_rise_K
            )
            self.assertAlmostEqual(
                d.observe(field[-1])[q.probe] / target, 1.0, delta=1e-4
            )
            self.assertLess(np.max(np.abs(bal["residual_J"])) / (power * 0.002), 1e-7)

    def test_consistent_transfer(self):
        laws, _ = qa.cw_laws()
        c = qa.consistent_transfer(laws, steps=96)
        fine = qa.consistent_transfer(laws, steps=192)
        self.assertTrue((fine.energy_rel < 1e-7).all())
        np.testing.assert_allclose(c.mean_K - st.T0, fine.mean_K - st.T0, rtol=0.002)
        self.assertLess(abs(fine.iloc[0].mean_K - 565.394), 0.2)
