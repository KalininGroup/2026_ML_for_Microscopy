import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tli import geometry, metrics, margin_inverse
from tli.bench import twins
from tli.solver import margin_loss
from tli.shift import calibration_pattern, calibrate

nominal, shifted = twins()


def test_solver_respects_bounds_and_beats_baseline():
    t = geometry('rings', 55, 80, 0.5)          # validation seed, not a test seed
    d, info = margin_inverse(nominal, t)
    assert np.isfinite(d).all() and d.min() >= 0 and d.max() <= nominal.process.cap
    ours = metrics(nominal.forward(d) >= 1, t, .5)['IoU']
    base = metrics(nominal.forward(nominal.inverse(t)[0]) >= 1, t, .5)['IoU']
    assert ours > base


def test_gradient_matches_finite_difference():
    t = geometry('dots', 51, 80, 0.5)
    d = np.random.default_rng(1).uniform(0, 2, t.shape)
    v, g = margin_loss([nominal], t, d, 24.0, 0.1, 1e-3)
    i = (40, 41); h = 1e-5
    dp = d.copy(); dp[i] += h
    vp, _ = margin_loss([nominal], t, dp, 24.0, 0.1, 1e-3)
    assert abs((vp - v) / h - g[i]) < 1e-4 * max(1, abs(g[i]))


def test_calibration_recovers_shift():
    pat = calibration_pattern()
    dose = margin_inverse(nominal, pat)[0]
    fit, _ = calibrate(nominal.process, shifted.forward(dose) >= 1, dose)
    p = shifted.process
    assert (fit.dx, fit.dy) == (p.dx, p.dy)
    assert abs(fit.gain - p.gain) < 0.03 and abs(fit.core - p.core) < 0.1


def test_torch_twin_matches_numpy():
    import torch
    from tli.cnn import TorchTwin
    d = np.random.default_rng(0).uniform(0, 4, (80, 80))
    a = nominal.forward(d)
    b = TorchTwin(nominal)(torch.tensor(d, dtype=torch.float32)[None, None])[0, 0].numpy()
    assert np.abs(a - b).max() < 1e-5


def test_v2_adjoint_and_portal_pair():
    import numpy as np
    from tli import v2
    tw = v2.tw
    s = tw.Settings.preset('SEM', 'PMMA/Si', family='bowtie', seed=2026)
    sim = v2.V2Sim(s)
    rng = np.random.default_rng(0)
    a, b = rng.random((80, 80)), rng.random((80, 80))
    assert np.isclose((sim.forward(a) * b).sum(), (a * sim.adjoint(b)).sum())
    t = tw.layout('bowtie', 2026)
    dose, _ = v2.solve(s, t)
    r = v2.evaluate_pair(*v2.portal_files(s, t, dose))
    assert r['inverse_iou'] == r['virtual_iou'] > 0.9


def test_feature_size():
    import numpy as np
    from tli.select import feature_size_nm
    t = np.zeros((80, 80))
    t[10:70, 20:24] = 1   # a 4 px = 2 nm wide line
    t[40:46, 50:56] = 1   # a 6 px = 3 nm square
    assert feature_size_nm(t) == 2.0
    assert feature_size_nm(np.zeros((80, 80))) == 0.0


def test_fast_write_keeps_iou_and_dose():
    import numpy as np
    from tli import v2, path
    tw = v2.tw
    s = tw.Settings.preset('STEM', 'HSQ/Si', family='lines', seed=5)
    t = tw.layout('lines', 5)
    nominal, _ = v2.solve(s, t)
    fast, info = path.fast_plan(s, t)
    sim = v2.V2Sim(s)
    assert v2.iou(v2.develop(sim, fast), t) >= v2.iou(v2.develop(sim, nominal), t)
    assert path.write_time(fast, s)[0] <= path.write_time(nominal, s)[0]
    r = path.ordered_recipe(fast, s)
    assert sorted((c['row'], c['col']) for c in r['commands']) == sorted(zip(*np.nonzero(fast > 0)))
    assert np.allclose(r['delivered_dose'], fast)
