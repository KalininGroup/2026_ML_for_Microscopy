import numpy as np
import pytest
from scipy.special import expit, logit

from find_it_measure_it.config import load_config
from find_it_measure_it.features import features_stage
from find_it_measure_it.pipeline import Context, load_stage
from find_it_measure_it.ingestion import load
from find_it_measure_it.brass_materials import (
    CLASSES,
    brass_classes,
    cu_zn_counts,
    brass_materials_stage,
    phase_mixture,
    separation,
)
from find_it_measure_it.core import Channel, Scene
from find_it_measure_it.sensors.eds import WALD_THRESHOLD, llr_binomial, block_wald
from synthetic_cases import synthetic_blocks, matched_fixed, generate, log_weights, sequential

F_CU, F_ZN, PI_ZN = 0.3223, 0.3819, 0.37  # constant from the synthetic case
LEVELS = (1 / 32, 1 / 16, 1 / 8, 1 / 4)  # fraction of half A counts: from 0.0078 to 0.0625 s per pixel


def calibration_error(p, y, n_bands=10):  # ECE: 10 equal bands in [0, 1]
    band = np.minimum((p * n_bands).astype(int), n_bands - 1)
    return sum(
        np.mean(band == b) * abs(p[band == b].mean() - y[band == b].mean()) for b in range(n_bands) if (band == b).any()
    )


def blocks3(x):
    return x[:90, :90].reshape(30, 3, 30, 3).sum((1, 3))


def case_b(seed):  # synthetic data generation based on lines 84-87 of the original case
    rng = np.random.default_rng(seed)
    n_zn = np.where(rng.random(2000) < PI_ZN, 9, 0)
    zn, cu = synthetic_blocks(rng, n_zn)
    return zn, cu, np.where(n_zn == 9, 1.0, -1.0)


def test_wald_is_the_case_b_sequential():
    assert WALD_THRESHOLD == pytest.approx(np.log(19))
    for s in range(20):
        zn, cu, _ = case_b(s)
        for a, b in zip(block_wald(zn, cu, F_CU, F_ZN), sequential(zn, cu, *log_weights(F_CU, F_ZN))):
            assert np.array_equal(a, b)


def test_wald_only_uses_steps_already_measured():
    zn, cu, _ = case_b(0)
    P, D, Q = block_wald(zn, cu, F_CU, F_ZN)
    for k in (1, 3, 8, 20, 64):
        p, d, q = block_wald(zn[:, :k], cu[:, :k], F_CU, F_ZN)
        ja = Q & (P <= k)
        assert np.array_equal(q, ja) and np.array_equal(p[ja], P[ja]) and np.array_equal(d[ja], D[ja])


def test_case_b_wald_errors_and_time():
    ez, ec, ratio = [], [], []
    for s in range(20):
        zn, cu, truth = case_b(s)
        k, dec, _ = block_wald(zn, cu, F_CU, F_ZN)
        ez.append(np.mean(dec[truth > 0] != 1))
        ec.append(np.mean(dec[truth < 0] != -1))
        kf, _ = matched_fixed(zn, cu, *log_weights(F_CU, F_ZN), truth, np.mean(dec != truth))
        ratio.append(k.mean() / kf)
    assert max(ez) <= 0.05 and max(ec) <= 0.05 and max(ratio) <= 0.70  # measured: 3.73%, 3.12% and 0.509
    assert (f"{np.median(ez):.2%}", f"{np.median(ec):.2%}", f"{np.median(ratio):.2f}") == ("2.70%", "2.44%", "0.46")


def test_calibration_in_case_b():
    worst = 0.0
    for s in range(20):
        zn, cu, truth = case_b(s)
        for k in (1, 2, 4, 8, 16):
            p = expit(llr_binomial(zn[:, :k].sum(1), cu[:, :k].sum(1), F_CU, F_ZN) + logit(PI_ZN))
            worst = max(worst, calibration_error(p, (truth > 0).astype(float)))
    assert worst <= 0.05  # measured: 0.0364


def test_brass_fractions_and_separation(data):
    cube = load("brass", data).channels["eds_cube"]
    cu, zn = cu_zn_counts(cube)
    mf = phase_mixture(cu, zn, cube.mask)
    assert mf.mu == pytest.approx([0.32231, 0.38193], abs=5e-6) and mf.weight == pytest.approx(
        [0.62781, 0.37219], abs=5e-6
    )
    assert separation(cu, zn, *mf.mu) == pytest.approx(3.4417, abs=5e-4)  # contract: 3.4 ± 0.2


def test_brass_classes(data):
    m, _, logv, ledger = brass_classes(load("brass", data))  # m: per-pixel mixture, which gives the rule
    assert m.D == pytest.approx(3.3578, abs=5e-4) and m.weight == pytest.approx([0.6353, 0.3647], abs=5e-4)
    assert set(logv) == set(CLASSES)
    e = ledger[0]
    assert (e.conclusion, e.value, e.state) == ("composition classes in the EDS", 2, "probable")
    assert e.contributions["eds_cube"] == pytest.approx(6.169, abs=5e-4)
    assert "90 × 90" in e.test and "above the 3.5%" in e.test


def test_calibration_on_the_brass_halves(data):
    scene = load("brass", data)
    cu, zn = (np.round(a).astype(np.int64) for a in cu_zn_counts(scene.channels["eds_cube"]))
    _, mf, _, _ = brass_classes(scene)
    (f_cu, f_zn), pi_zn = mf.mu, mf.weight[1]
    odd = np.add.outer(np.arange(30), np.arange(30)) % 2 == 1
    errors = {t: [] for t in LEVELS}
    for s in range(100, 120):
        rng = np.random.default_rng(s)
        cu_a, zn_a = rng.binomial(cu, 0.5), rng.binomial(zn, 0.5)
        total = blocks3((llr_binomial(zn - zn_a, cu - cu_a, f_cu, f_zn) + logit(pi_zn) > 0).astype(int))
        pure, y = (total == 0) | (total == 9), (total == 9).astype(float)
        base = {side: y[pure & (odd == side)].mean() for side in (False, True)}
        for t in LEVELS:
            L = blocks3(llr_binomial(rng.binomial(zn_a, t), rng.binomial(cu_a, t), f_cu, f_zn))
            p = expit(L + logit(np.where(odd, base[False], base[True])))  # the base comes from the other parity
            errors[t].append(calibration_error(p[pure], y[pure]))
    assert max(np.median(v) for v in errors.values()) <= 0.05  # measured: 0.0456 at 1/32


def test_brass_stage_and_the_regions(data, tmp_path):
    ctx = Context("brass", load_config("brass"), data, tmp_path)
    for stage in (load_stage, brass_materials_stage, features_stage):
        stage(ctx)
    mat = ctx.results["materials"]
    assert mat["channel"] == "eds_cube" and mat["classes"] == CLASSES == load_config("brass").classes
    assert mat["not_applicable"] == {}
    assert list(mat["weights"]) == list(mat["logv"]) == CLASSES
    assert mat["weights"] == pytest.approx({"Cu-rich": 0.62781, "Zn-rich": 0.37219}, abs=5e-6)
    valid = mat["labels"] >= 0
    posterior = np.stack([mat["logv"][c] + np.log(mat["weights"][c]) for c in mat["classes"]])
    assert valid.all() and np.array_equal(posterior.argmax(0)[valid], mat["labels"][valid])
    assert np.mean(mat["labels"] == 1) == pytest.approx(0.3679, abs=5e-5)
    regs = [f for f in ctx.results["feature_objects"] if f.kind == "region"]
    assert sorted(int(f.mask.sum()) for f in regs) == [32, 2824]


def test_single_phase_eds_gives_a_single_label(tmp_path):
    # the one-class world of case f, 256 × 256
    g = generate(np.random.default_rng(0), "1 class, Gaussian")
    # 744 Cu K + Zn K counts, the median of brass
    zn = np.round((0.35 + 0.0175 * g) * 744)
    mask = np.ones(g.shape, bool)
    mask[0, 0] = False
    cube = Channel("eds_cube", np.stack([744 - zn, zn], -1), mask, (0.44, 0.44), "counts", {}, np.array([8.0, 8.6]))
    ctx = Context("brass", load_config("brass"), tmp_path, tmp_path)
    ctx.scene = Scene("brass", {"eds_cube": cube}, {}, [])
    brass_materials_stage(ctx)
    mat = ctx.results["materials"]
    assert mat["classes"] == ["single"] and mat["logv"] is None and mat["weights"] is None
    assert mat["labels"][0, 0] == -1 and (mat["labels"][mask] == 0).all()
    e = mat["ledger"][0]
    assert e.value == 1 and e.contributions == {"eds_cube": 0.0} and "maximum weight of false splits" not in e.test
