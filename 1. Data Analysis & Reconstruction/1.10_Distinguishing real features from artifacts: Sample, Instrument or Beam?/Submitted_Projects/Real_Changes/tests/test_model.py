"""The model classes: saving and loading parameters, changing the rule order, and the reproduced headline numbers."""
from pathlib import Path

import pytest

from origin.data import challenge, score, synthetic
from origin.model import RULES, Ensemble, OriginModel, rule

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def model():
    return OriginModel.load(ROOT / "config" / "config.toml")


def test_saved_parameters_load_back_the_same(model, tmp_path):
    again = OriginModel.load(model.save(tmp_path / "params.toml"))
    val = challenge().labelled()
    assert again.params == model.params
    assert again.predict(val.evidence, val.cases).equals(model.predict(val.evidence, val.cases))


def test_headline_numbers():
    """The submitted method: 5 cross-validated models (out of fold on the 30, majority vote on the 120)."""
    models = Ensemble.load(ROOT / "config" / "cv")
    val, test = challenge().labelled(), synthetic(range(21, 25))
    assert score(models.predict(val.evidence, val.cases)["origin"].to_dict(), val)["challenge_score"] == 87.7
    assert models.correct(test.evidence, test.cases, test.labels) == 113


def test_a_rule_left_out_never_decides(model):
    val = challenge().labelled()
    answers = model.without("beam").predict(val.evidence, val.cases)
    assert "beam" not in set(answers["origin"]) and "beam" not in answers.columns


def test_a_new_rule_can_be_added(model):
    @rule("always_instrument", "instrument", "test rule")
    def _always(m, p):
        return 1.0, 0

    try:
        val = challenge().labelled()
        answers = model.with_order(["always_instrument", *model.order]).predict(val.evidence, val.cases)
        assert set(answers["origin"]) == {"instrument"}
    finally:
        del RULES["always_instrument"]


def test_unknown_rule_is_refused(model):
    with pytest.raises(ValueError):
        model.with_order(["no_such_rule"])
