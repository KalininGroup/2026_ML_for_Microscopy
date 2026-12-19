"""Source, microscopy, notebook and controls checks."""

import unittest
import numpy as np
import nbformat
from pulsemap import microscopy as m, study as st
from pulsemap.controls import dashboard


class Movies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = m.analyze()

    def test_input_integrity(self):
        self.assertEqual(len(st.protocol()), 4)
        self.assertEqual(len(self.a["registration"]), 20)
        self.assertEqual(len(self.a["peaks"]), 22)
        self.assertEqual(len(self.a["bands"]), 90)
        self.assertFalse(self.a["bands"].boundary_hit.any())
        for film in ("S1", "S2"):
            self.assertEqual(self.a["raw"][film]["full80"].shape, (678, 678, 3))
            self.assertEqual(self.a["raw"][film]["roi"].shape, (10, 304, 304))
        self.assertAlmostEqual(self.a["scales"]["S1"], 5 / 168)
        self.assertAlmostEqual(self.a["scales"]["S2"], 10 / 169)

    def test_matching(self):
        rng = np.random.default_rng(128)
        im = rng.normal(size=(304, 304))
        x, y, ncc, raw = m.correlate(im, np.roll(im, (-16, 11), axis=(0, 1)), 176, 2.0)
        self.assertEqual((x, y), (11, -16))
        self.assertGreater(ncc, 0.999)
        reg = self.a["registration"]
        self.assertTrue((reg.ncc >= reg.before_ncc - 1e-6).all())
        self.assertFalse(reg.at_search_boundary.any())

    def test_synthetic_period(self):
        # Pure sinusoid at 0.7 nm with the S1 scale, independent of TEM observations.
        s = 5 / 168
        z = np.tile(np.sin(2 * np.pi * np.arange(124) * s / 0.7)[:, None], (1, 124))
        f, p = m.spectrum(z, s)
        i, j = np.unravel_index(p.argmax(), p.shape)
        self.assertAlmostEqual(1 / np.hypot(f[i], f[j]), 0.7, delta=0.02)

    def test_controls(self):
        z = self.a["peaks"]
        x = z.query("movie=='S2' and frame in [0,80]").period_nm.values
        self.assertLess(abs(x[1] - x[0]), 0.005)
        y = (
            self.a["bands"]
            .query("frame==80 and angle_deg==20.5 and offset_px==0")
            .iloc[0]
        )
        np.testing.assert_allclose([y.d12_nm, y.d23_nm], np.array([22, 23]) * 5 / 168)


class Interface(unittest.TestCase):
    def test_notebook(self):
        book = nbformat.read(st.ROOT / "PulseMap.ipynb", 4)
        nbformat.validate(book)
        codes = [c for c in book.cells if c.cell_type == "code"]
        self.assertTrue(all(c.execution_count for c in codes))
        self.assertFalse(
            any(o.output_type == "error" for c in codes for o in c.outputs)
        )
        self.assertEqual(
            sum("image/png" in o.get("data", {}) for c in codes for o in c.outputs), 14
        )
        self.assertIn("widgets", book.metadata)

    def test_slider_redraw_and_reset(self):
        ui = dashboard(st.Config())
        controls, reset, output = ui.children
        old = bytes(output.value)
        self.assertTrue(old.startswith(b"\x89PNG"))
        controls.children[0].value = 0.0
        self.assertNotEqual(bytes(output.value), old)
        reset.click()
        self.assertEqual(bytes(output.value), old)
        for w in controls.children:
            w.close()
        for w in ui.children:
            w.close()
        ui.close()


class InverseInterface(unittest.TestCase):
    def test_signed_slider(self):
        from pulsemap.controls import passivity_lab

        widget = passivity_lab()
        controls, out = widget.children
        self.assertIn("Passive fit", out.value)
        controls.children[0].value = 0.0
        self.assertIn("Incompatible", out.value)
        self.assertIn("-0.306", out.value)
        controls.children[3].value = 5.0
        self.assertIn("Passive fit", out.value)
        for obj in [*controls.children, controls, out, widget]:
            obj.close()
