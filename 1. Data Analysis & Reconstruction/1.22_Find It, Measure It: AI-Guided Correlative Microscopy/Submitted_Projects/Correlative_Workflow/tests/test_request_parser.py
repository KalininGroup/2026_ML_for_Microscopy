import pytest
from pydantic import ValidationError

from find_it_measure_it.config import load_config
from find_it_measure_it.request_parser import QUERY_SCHEMA, Query, parse_request, interpret

BRIEF = "Find Cu-rich regions with notable surface relief and recommend where to measure roughness"


def test_request_from_the_brief_becomes_a_valid_query():
    c, text = parse_request(BRIEF)
    assert c == Query(objective="roughness", feature="region", material={"class_name": "Cu-rich"}, relief={})
    assert "Cu-rich" in text and "3 × the AFM noise" in text
    assert Query.model_validate_json(c.model_dump_json()) == c


def test_interpretation_states_the_applied_relief_rule():
    c, text = parse_request(BRIEF)
    assert interpret(c, "3 × noise") == text  # the default rule: the parser's text
    relative = interpret(c, "relative")
    assert "relative rule" in relative and "noise" not in relative
    assert "no rule applies" in interpret(c, None) and "noise" not in interpret(c, None)
    with_threshold, text = parse_request("find regions with relief above 5 nm and recommend where to measure roughness")
    assert interpret(with_threshold, "query") == text and "above 5.00 nm" in text
    assert "relief: no predicate" in interpret(Query(objective="stiffness"), None)


@pytest.mark.parametrize(
    "sample, expected",
    [
        ("brass", dict(objective="roughness", feature="region", material={"class_name": "Cu-rich"}, relief={})),
        (
            "polymer",
            dict(objective="stiffness", feature="domain", material={"class_name": "soft"}, high_resolution=True),
        ),
        (
            "wire",
            dict(
                objective="composition", feature="filament", material={"class_name": "Nb-rich"}, relief={}, element="Sn"
            ),
        ),
    ],
)
def test_sample_requests(sample, expected):
    assert parse_request(load_config(sample).example_request)[0] == Query(**expected)


def test_request_numbers():
    c, _ = parse_request(
        "find Zn-rich regions with relief above 5 nm and recommend where to measure roughness in 30 min"
    )
    assert c.material.class_name == "Zn-rich" and c.relief.min_rms_nm == 5.0 and c.budget_s == 1800.0
    c, _ = parse_request("find Zn-rich regions with relief above 2.5 nm and measure roughness within 2 h")
    assert c.relief.min_rms_nm == 2.5 and c.budget_s == 7200.0


@pytest.mark.parametrize(
    "text",
    [
        "make a coffee",
        "find Cu-rich and Zn-rich regions and recommend where to measure roughness",
        "find Cu-rich regions and recommend where to measure roughness and measure stiffness",
    ],
)
def test_out_of_vocabulary_or_ambiguous_fails(text):
    with pytest.raises(ValueError):
        parse_request(text)


def test_schema_rejects_invalid_query():
    assert QUERY_SCHEMA["required"] == ["objective"]
    for wrong in (
        {"objective": "brilho"},
        {"objective": "roughness", "relief": {"min_rms_nm": -1}},
        {"objective": "composition"},
        {"objective": "roughness", "element": "Sn"},
    ):
        with pytest.raises(ValidationError):
            Query.model_validate(wrong)
