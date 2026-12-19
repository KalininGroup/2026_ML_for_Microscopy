"""Offline tests (no network): python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afmac import core, engine, tipest  # noqa: E402
from afmac.challenges import Guard, amplitude_ladder, goto  # noqa: E402

NM = 1e-9


def fake_line(n, amp, phase, maxf, height=None, setpoint=10e-9):
    pts = len(amp)
    h = np.zeros(pts) if height is None else height
    d = {"Trace": None, "Retrace": None}
    data = {ch: {k: np.array(v, float) for k in d} for ch, v in
            (("Amplitude", amp), ("Phase", phase), ("MaxForce", maxf), ("MinForce", -np.ones(pts) * 1e-9),
             ("Height", h))}
    return {"number": n, "setpoint": setpoint, "data": data, "metrics": {}}


def inst():
    return core.Instrument(k=3.43, f0=60.5e3, q=120, drive_freq=60.4e3, m_per_drive_volt=520e-9,
                           amp_invols=54.5e-9, free_phase=90, A0_tune=54.5e-9, probe="AC240")


class TestTip(unittest.TestCase):
    def test_blind_recovers_sharp_tip(self):
        rng = np.random.default_rng(0)
        m, pix, R = 8, 1 * NM, 4 * NM
        S = rng.normal(0, 0.5e-9, (80, 80))
        S[rng.random(S.shape) < 0.01] += 2e-9
        yy, xx = np.mgrid[-m:m + 1, -m:m + 1] * pix
        P = -(xx ** 2 + yy ** 2) / (2 * R)
        W = sliding_window_view(np.pad(S, m, mode="edge"), P.shape)
        I = (W + P[::-1, ::-1][None, None]).max(axis=(2, 3))
        est = tipest.fit_radius(tipest.blind_tip(I, m, thresh=0.02e-9), pix, depth=1 * NM)
        self.assertAlmostEqual(est["R"] / R, 1.0, delta=0.15)

    def test_invert_monotone(self):
        table = {"radius": [2e-9, 5e-9, 10e-9, 50e-9], "minforce": [-1.3e-9, -1.4e-9, -1.6e-9, -4.4e-9],
                 "spread": [0.02e-9] * 4}
        R, (lo, hi) = tipest.invert(table, -1.5e-9)
        self.assertTrue(5e-9 < R < 10e-9)
        self.assertTrue(lo <= R <= hi)

    def test_tables_monotone_if_present(self):
        for f in tipest.TABLES.glob("*.json"):
            t = tipest.load_table(f.stem)
            F = -np.array(t["minforce"])
            self.assertGreater(F[-1], F[0], f.stem)


class TestControl(unittest.TestCase):
    def test_oscillation_signature(self):
        prev = {"amp_err_abs": 100e-12, "gain": 20, "lag1": 0.5}
        ok = {"amp_err_abs": 70e-12, "gain": 30, "lag1": 0.4}
        ring = {"amp_err_abs": 70e-12, "gain": 30, "lag1": -0.5}
        cliff = {"amp_err_abs": 280e-12, "gain": 38, "lag1": 0.3}
        self.assertFalse(engine.oscillating(prev, ok))
        self.assertTrue(engine.oscillating(prev, ring))
        self.assertTrue(engine.oscillating(prev, cliff))

    def test_guard_backs_off_on_force(self):
        g = Guard(inst(), 10e-9, 0.5, 20.0, 1.0, check=lambda s: -1 if s["fmax"] > 2e-9 else 1)
        n = 64
        line = fake_line(0, np.full(n, 5e-9), np.full(n, 120.0), np.r_[np.zeros(n - 1), 3e-9], setpoint=5e-9)
        out = g.update(line)
        self.assertAlmostEqual(g.r, 0.55)
        self.assertGreater(out["setpoint_ac"], inst().setpoint_for(10e-9, 0.5))

    def test_line_stats(self):
        n = 50
        s = core.line_stats(fake_line(3, np.full(n, 5e-9), np.r_[np.full(n - 5, 120.0), np.full(5, 80.0)],
                                      np.zeros(n), setpoint=5e-9), A0=10e-9)
        self.assertAlmostEqual(s["rep_frac"], 0.1)
        self.assertAlmostEqual(s["amp_err_abs"], 0.0)

    def test_amplitude_ladder_limits(self):
        lad = amplitude_ladder(inst())
        self.assertGreaterEqual(lad[0], 0.012 / 0.3 * inst().amp_invols - 1e-15)
        self.assertTrue(all(b > a for a, b in zip(lad, lad[1:])))

    def test_goto_inserts_free_line_when_amplitude_drops(self):
        ctx = engine.Ctx(inst(), {"scan_rate": 1.0, "gain": 10})
        ctx.A0 = 40e-9
        gen = goto(ctx, 10e-9, 0.4)
        first = next(gen)
        self.assertAlmostEqual(first["setpoint_ac"], inst().setpoint_for(10e-9, 0.95))
        second = gen.send({})
        self.assertAlmostEqual(second["setpoint_ac"], inst().setpoint_for(10e-9, 0.4))

    def test_dilate_flat_is_identity(self):
        prof = np.zeros(40)
        tip = core.tip_array(1e-9, 10e-9, 20)
        self.assertTrue(np.allclose(core.dilate(prof, 1e-9, tip), 0))


if __name__ == "__main__":
    unittest.main()
