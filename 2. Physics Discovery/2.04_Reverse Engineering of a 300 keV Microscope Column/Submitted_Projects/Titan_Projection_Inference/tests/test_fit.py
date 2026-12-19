"""Tests for the inverse problem: target construction, solver and submission."""
from __future__ import annotations

import inspect
import json

import numpy as np
import pytest
from mlm3.column_oracle.identifiability import NominalModel

import calibrate
import design
import fit


# ------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def plan() -> dict:
    return design.build_plan("L1")


@pytest.fixture(scope="module")
def commands(plan) -> list[dict]:
    return [s["commands"] for s in plan["settings"][:6]]


@pytest.fixture(scope="module")
def ht(plan) -> list[float]:
    return [float(s["acquisitions"][0]["ht_offset_V"]) for s in plan["settings"][:6]]


@pytest.fixture()
def nominal() -> NominalModel:
    model = NominalModel("L1")
    model.set_params({})              # drop the maps cached at construction
    return model


# ------------------------------------------------------------------- parameters


def test_the_level_has_18_hidden_parameters(nominal):
    assert len(fit.parameter_names(nominal)) == 18


def test_prior_box_spans_two_and_a_half_sigma(nominal):
    names = fit.parameter_names(nominal)
    nom, sig, lo, hi = fit.prior_box(nominal, names)
    assert np.allclose(lo, nom - 2.5 * sig)
    assert np.allclose(hi, nom + 2.5 * sig)
    assert np.all(sig > 0)


# ----------------------------------------------------------------------- model


def test_model_vector_is_the_public_observables(nominal, commands, ht):
    vector = fit.model_vector(nominal, commands, ht)
    assert vector.shape == (len(commands), len(fit.OBSERVABLES))

    fresh = NominalModel("L1")
    fresh.set_params({})
    calibrate.apply_commands(fresh, commands[0])
    fresh.specimen_in = True
    fresh.ht_offset_V = ht[0]
    full, _ = fresh.observables()
    cols = [fit.MODEL_INDEX[o] for o in fit.OBSERVABLES]
    expected = np.array([full[c] * fit.MODEL_SCALE.get(o, 1.0)
                         for c, o in zip(cols, fit.OBSERVABLES)])
    assert np.allclose(vector[0], expected)


def test_observable_document_mode_must_match_the_fast_calibration_operator():
    fast = {"extraction_mode": "fast_single", "shots": []}
    assert fit.validate_observable_document(fast) == "fast_single"

    legacy_fast = {"shots": [{"quality": {"n_variants": 1}}]}
    assert fit.validate_observable_document(legacy_fast) == "fast_single"

    ensemble = {"extraction_mode": "ensemble_12", "shots": []}
    with pytest.raises(ValueError, match="fast_single"):
        fit.validate_observable_document(ensemble)


def test_observable_document_mode_must_match_the_calibration_operator():
    """The document's mode is checked against the mode that was expected.

    The two modes are set independently, because on practice seed 3 the
    mismatched pair (12-variant document, fast calibration) gives a markedly
    better accuracy than the matched one (0.4098 against 0.1873): the matched
    pair converges to the lowest model cost, and the model moves ``log M``
    about three and a half times too far, so a converged model fit is a badly
    wrong answer.  What must never happen is a *silent* mismatch: the document
    is rejected unless its mode is the one that was asked for.
    """
    fast = {"extraction_mode": "fast_single", "shots": []}
    ensemble = {"extraction_mode": "ensemble_12", "shots": []}

    # default calibration is fast_single
    assert fit.validate_observable_document(fast) == "fast_single"
    with pytest.raises(ValueError, match="fast_single"):
        fit.validate_observable_document(ensemble)

    # an ensemble document is accepted when it is the one that was expected
    assert fit.validate_observable_document(ensemble, "ensemble_12") == "ensemble_12"
    # and the fast_single one is refused in that case
    with pytest.raises(ValueError, match="ensemble_12"):
        fit.validate_observable_document(fast, "ensemble_12")


def test_fit_run_records_both_extraction_modes(tmp_path):
    """The output says which operator read the data and which calibrated it."""
    import inspect

    source = inspect.getsource(fit.fit_run)
    assert "observables_mode" in source
    assert "calibration_mode" in source


def test_simulate_task_forwards_the_extraction_operator(tmp_path, monkeypatch):
    """The pool worker has to simulate with the same operator as the data."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(json.dumps(
        {"images": [{"shot_id": "L1-ref-000-a0"}]}))

    seen: list[bool] = []

    def fake_calibrate(run_dir, *, seeds, quiet, params, angle_reference_deg,
                       ensemble=False):
        seen.append(bool(ensemble))
        return {"settings": []}

    monkeypatch.setattr(calibrate, "calibrate", fake_calibrate)

    fit._simulate_task((str(run_dir), {}, (1,), None, True))
    fit._simulate_task((str(run_dir), {}, (1,), None, False))
    fit._simulate_task((str(run_dir), {}, (1,), None))      # legacy payload
    assert seen == [True, False, False]


def test_calibration_records_its_extraction_mode():
    """The mode travels with the calibration so it can be cross-checked."""
    source = inspect.getsource(calibrate.calibrate)
    assert "extraction_mode" in source
    assert "ensemble=ensemble" in source


def test_measured_vector_reads_every_observable():
    observables = {"shots": [
        {"beam_cam_m": [1e-6, -2e-6], "log_magnification": 3.0,
         "beam_radius_m": 4.0e-5, "angle_deg": -13.0},
        {"beam_cam_m": None, "log_magnification": None},
        {"log_magnification": 2.5, "beam_radius_m": 0.0},
    ]}
    out = fit.measured_vector(observables)
    assert out.shape == (3, len(fit.OBSERVABLES))
    assert np.allclose(out[0], [1e-6, -2e-6, 3.0, np.log(4.0e-5), -13.0])
    assert np.isnan(out[1]).all()
    assert np.isnan(out[2, :2]).all() and out[2, 2] == 2.5
    assert np.isnan(out[2, 3])          # log of a zero radius is not usable


def test_quality_flags_do_not_delete_measured_observables():
    """Flags stay in the document as diagnostics; they no longer drop rows.

    Deleting the flagged entry was tried and measured: it removed all three
    observables of ``L1-ref-016-a0``, the only setting that excites
    ``projector_lens_2``, and cost the model stage a factor of 18 on iteration
    0 (6.896.260 -> 380.156).  Worse, the *simulated* flags are produced by
    calibrating at the current guess, so the mask became a function of theta
    and the least-squares problem changed rows between iterations.  The flags
    remain recorded in the observables document; see
    docs/INFORME_ANALISIS_Y_HALLAZGOS.md section 5.5.
    """
    observables = {"shots": [
        {"beam_cam_m": [1e-6, -2e-6], "log_magnification": 3.0,
         "beam_radius_m": 4.0e-5, "angle_deg": -13.0,
         "flags": ["near_nyquist", "no_second_order", "unstable",
                   "near_branch", "non_orthogonal", "few_periods"]},
        {"beam_cam_m": [1e-6, -2e-6], "log_magnification": 3.0,
         "beam_radius_m": 4.0e-5, "angle_deg": -13.0, "flags": []},
    ]}
    out = fit.measured_vector(observables)
    expected = [1e-6, -2e-6, 3.0, np.log(4.0e-5), -13.0]
    assert np.allclose(out[0], expected)      # every flag set, row kept
    assert np.allclose(out[1], expected)      # identical when the flags are gone
    assert np.array_equal(out[0], out[1])


def test_quality_flags_do_not_delete_simulated_observables():
    """The simulated side is filtered by the same helper, so it must not be either."""
    base = {"beam_cam_m": [1e-6, 2e-6], "log_magnification": 4.0,
            "envelope_radius_m": 2e-5, "angle_deg": 1.5}
    flagged = dict(base, flags=["near_nyquist", "no_second_order", "unstable"])
    calibration = {"settings": [
        {"shot_id": "a", "simulated": flagged},
        {"shot_id": "b", "simulated": dict(base, flags=[])},
    ]}
    out = fit.simulated_vector(calibration, ["a", "b"], (2, len(fit.OBSERVABLES)))
    assert np.array_equal(out[0], out[1])
    assert np.allclose(out[0], [1e-6, 2e-6, 4.0, np.log(2e-5), 1.5])


def test_measured_angle_reference_uses_the_first_valid_real_shot():
    observables = {"shots": [
        {"angle_deg": None},
        {"angle_deg": 41.5},
        {"angle_deg": 43.0},
    ]}
    assert fit.measured_angle_reference(observables) == pytest.approx(41.5)


def test_simulated_vector_aligns_by_shot_id():
    calibration = {"settings": [
        {"shot_id": "b", "simulated": {"beam_cam_m": [1e-6, 2e-6],
                                       "log_magnification": 4.0,
                                       "envelope_radius_m": 2e-5,
                                       "angle_deg": 1.5}},
        {"shot_id": "a", "simulated": None},
    ]}
    out = fit.simulated_vector(calibration, ["a", "b"], (2, len(fit.OBSERVABLES)))
    assert np.isnan(out[0]).all()
    assert np.allclose(out[1], [1e-6, 2e-6, 4.0, np.log(2e-5), 1.5])


def test_build_target_cancels_the_measurement_bias():
    raw = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    sim = np.array([[0.1, 0.1, 0.1], [np.nan, np.nan, np.nan]])
    model = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
    target, mask = fit.build_target(raw, sim, model)
    # calibrated row: raw - sim + model, the operator cancels to first order
    assert np.allclose(target[0], raw[0] - sim[0] + model[0])
    # uncalibrated row: dropped.  Falling back to the raw measurement would
    # feed the extractor's bias (34 sigma in log M) into the residual.
    assert np.isnan(target[1]).all() and not mask[1].any()
    assert mask[0].all()


def test_build_target_masks_missing_measurements():
    raw = np.array([[1.0, 2.0, np.nan]])
    target, mask = fit.build_target(raw, None, raw)
    assert not mask[0, 2] and mask[0, :2].all()


# ----------------------------------------------------------------------- solver


def test_solve_reduces_the_cost(nominal, commands, ht):
    names = fit.parameter_names(nominal)
    nom, sig, lo, hi = fit.prior_box(nominal, names)
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float),
                          (len(commands), len(fit.OBSERVABLES))).copy()

    clean = fit.model_vector(nominal, commands, ht)
    target = clean.copy()
    target[0, 2] += 10 * fit.SIGMA[2]           # an obvious discrepancy in log M
    mask = np.ones_like(target, dtype=bool)
    initial = 0.5 * float(np.sum(((clean - target) / sigma) ** 2))

    start = fit.solve(target, mask, nominal, commands, ht, names, nom, sig, lo, hi,
                      sigma, nom, betas=(1.0,), max_iter=4, quiet=True)
    assert start["cost"] < initial
    end = fit.solve(target, mask, nominal, commands, ht, names, nom, sig, lo, hi,
                    sigma, start["theta"], betas=(1.0,), max_iter=4, quiet=True)
    assert end["cost"] <= start["cost"]
    assert np.all(end["theta"] >= lo) and np.all(end["theta"] <= hi)


def test_posterior_sigma_is_below_the_prior(nominal, plan):
    commands = [s["commands"] for s in plan["settings"]]
    ht = [float(s["acquisitions"][0]["ht_offset_V"]) for s in plan["settings"]]
    names = fit.parameter_names(nominal)
    nom, sig, lo, hi = fit.prior_box(nominal, names)
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float),
                          (len(commands), len(fit.OBSERVABLES))).copy()
    target = fit.model_vector(nominal, commands, ht)
    mask = np.ones_like(target, dtype=bool)

    unc = fit.posterior_sigma(target, mask, nominal, commands, ht, names,
                              nom, sig, lo, hi, sigma, nom)
    assert unc.shape == (18,)
    assert np.all(unc > 0)
    assert np.all(unc < sig)          # the images constrain every parameter


# ------------------------------------------------------------------- submission


def test_submission_writes_the_scorer_format(tmp_path):
    document = {
        "level": "L1", "seed": 3, "acquisitions": 37,
        "parameters": ["diffraction_lens.gain", "image_deflector_lower.z_mm"],
        "theta": [1.004, 992.0],
        "prior_sigma": [0.05, 2.0],
        "posterior_sigma": [0.001, 0.05],
    }
    path = tmp_path / "submission.json"
    out = fit.submission(document, path, team="t", floor=0.1,
                         identifiability={"diffraction_lens.gain": "well"})
    assert json.loads(path.read_text()) == out
    assert out["level"] == "L1" and out["seed"] == 3
    assert out["acquisitions"] == 37
    # max(posterior, floor * prior): 0.005 and 0.2
    assert out["estimates"]["diffraction_lens"]["gain"] == pytest.approx(
        [1.004, 0.005])
    assert out["estimates"]["image_deflector_lower"]["z_mm"] == pytest.approx(
        [992.0, 0.2])
    assert out["identifiability"] == {"diffraction_lens.gain": "well"}


def test_direct_cost_penalises_a_mismatched_simulation():
    raw = np.zeros((4, len(fit.OBSERVABLES)))
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float), raw.shape)
    usable = np.isfinite(raw)
    zero = np.zeros(18)

    same, total, n = fit.direct_cost(raw.copy(), raw, sigma, usable, zero)
    assert same == 0.0 and total == 0.0 and n == raw.size

    far = raw.copy()
    far[0, 0] += 10 * fit.SIGMA[0]
    worse, _, _ = fit.direct_cost(far, raw, sigma, usable, zero)
    assert worse == pytest.approx(0.5 * 100)        # (10 sigma)^2 / 2

    missing = far.copy()
    missing[1, 2] = np.nan                          # simulation produced nothing
    _, _, n2 = fit.direct_cost(missing, raw, sigma, usable, zero)
    assert n2 == raw.size - 1                       # dropped, never zero-filled

    _, with_prior, _ = fit.direct_cost(raw, raw, sigma, usable, np.ones(18))
    assert with_prior == pytest.approx(0.5 * 18)    # the prior as extra rows


def test_the_residual_clip_bounds_one_entry_without_deleting_it():
    """The barrier is one row with a +142 sigma residual.

    The clip keeps that row (it is never removed and it still counts as a
    usable entry) but stops it from dominating the objective.  Without the
    clip, the row's cost grows quadratically; with it, the cost saturates at
    ``K^2 / 2`` per entry.
    """
    raw = np.zeros((4, len(fit.OBSERVABLES)))
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float), raw.shape)
    usable = np.isfinite(raw)
    zero = np.zeros(18)

    far = raw.copy()
    far[0, 0] += 20 * fit.SIGMA[0]
    plain, _, n_plain = fit.direct_cost(far, raw, sigma, usable, zero)
    clipped, _, n_clipped = fit.direct_cost(far, raw, sigma, usable, zero,
                                            residual_clip=3.0)

    assert plain == pytest.approx(0.5 * 400)
    assert clipped == pytest.approx(0.5 * 9)
    # the entry is still there
    assert n_clipped == n_plain == raw.size

    # a small residual is untouched
    near = raw.copy()
    near[0, 0] += 1 * fit.SIGMA[0]
    assert fit.direct_cost(near, raw, sigma, usable, zero,
                           residual_clip=3.0)[0] == pytest.approx(0.5)


def test_the_common_mode_is_absorbed_per_observable():
    """A shift that every configuration shares is not a signature of theta.

    Along the line between the archived estimate and the truth the signed mean
    residual of ``log_magnification`` swings to -3.7 sigma and of
    ``angle_deg`` to +4.4 sigma at the midpoint, while it is ~0 at both ends.
    That is a path artefact, and the descent has to be able to step over it.
    """
    raw = np.zeros((6, len(fit.OBSERVABLES)))
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float), raw.shape)
    usable = np.isfinite(raw)
    zero = np.zeros(18)

    shifted = raw.copy()
    shifted[:, fit.OBSERVABLES.index("log_magnification")] += 4 * fit.SIGMA[2]
    shifted[:, fit.OBSERVABLES.index("angle_deg")] -= 3 * fit.SIGMA[4]

    plain, _, _ = fit.direct_cost(shifted, raw, sigma, usable, zero)
    centred, _, _ = fit.direct_cost(shifted, raw, sigma, usable, zero,
                                    common_mode=True)

    assert plain > 0
    # the common mode is gone, so what is left is the pattern across rows
    assert centred == pytest.approx(0.0, abs=1e-9)
    # and the option is off by default
    assert fit.direct_cost(shifted, raw, sigma, usable, zero)[0] == pytest.approx(plain)


def test_centering_keeps_the_pattern_and_ignores_missing_rows():
    residual = np.zeros((4, 3))
    residual[:, 0] = 2.0
    residual[:, 1] = np.array([1.0, 3.0, 5.0, np.nan])
    ok = np.isfinite(residual)

    centred = fit.center_common_mode(residual, ok)

    # column 0: a pure common mode disappears
    assert centred[:, 0].tolist() == [0.0, 0.0, 0.0, 0.0]
    # column 1: the mean over the usable rows (3) is removed, the pattern stays
    assert centred[:3, 1].tolist() == [-2.0, 0.0, 2.0]
    # the missing row is not counted in the mean and stays zero
    assert centred[3, 1] == 0.0


def test_direct_cost_rejects_a_candidate_that_drops_an_observable():
    raw = np.zeros((4, len(fit.OBSERVABLES)))
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float), raw.shape)
    usable = np.isfinite(raw)
    required = usable.copy()
    candidate = raw.copy()
    candidate[0, 0] = np.nan

    data, total, count = fit.direct_cost(
        candidate, raw, sigma, usable, np.zeros(18), required_mask=required
    )
    assert data == float("inf")
    assert total == float("inf")
    assert count == 0


def test_direct_cost_accepts_a_candidate_that_recovers_an_observable():
    """Only losing a baseline row can lower the cost, so only that is barred.

    ``usable`` comes from the measurement, so a row the run never produced can
    never come back.  What a candidate can recover is a row the *baseline*
    simulation failed to produce, and such a row only adds a non-negative term:
    it cannot pay for the rest.  Demanding exact equality instead would reject
    every step taken where the baseline mask sits on the edge of a failed
    extraction, which is exactly where the optimum lives.
    """
    raw = np.zeros((4, len(fit.OBSERVABLES)))
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float), raw.shape)
    usable = np.isfinite(raw)                     # the run measured every row

    baseline = raw.copy()
    baseline[0, 0] = np.nan                       # the baseline simulation failed here
    required = usable & np.isfinite(baseline)
    assert not required[0, 0]

    candidate = raw.copy()                        # the candidate simulates it
    candidate[0, 0] = 1.0

    data, total, count = fit.direct_cost(
        candidate, raw, sigma, usable, np.zeros(18), required_mask=required
    )
    assert np.isfinite(data)
    assert count == raw.size
    # The recovered row contributes its own residual on top of the baseline's.
    expected = 0.5 * (1.0 / fit.SIGMA[0]) ** 2
    assert data == pytest.approx(expected)


def test_submission_derives_the_identifiability_map(tmp_path):
    document = {
        "level": "L1", "seed": 3, "acquisitions": 37,
        "parameters": ["diffraction_lens.gain"], "theta": [1.0],
        "prior_sigma": [0.05], "posterior_sigma": [0.001],
    }
    out = fit.submission(document, tmp_path / "s.json")
    assert len(out["identifiability"]) == 18
    assert set(out["identifiability"].values()) == {"well"}
