"""Requests: the query schema and the deterministic parser, with a closed vocabulary in Portuguese and English."""

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from find_it_measure_it.core import format_number
from find_it_measure_it.relief import NOISE_FACTOR, Z_RELIEF
from find_it_measure_it.sensors.afm import BAND_UM


class Material(BaseModel):
    class_name: str  # canonical name: 'Cu-rich', 'soft', 'Nb-rich'


class Relief(BaseModel):
    min_rms_nm: float | None = Field(None, gt=0)  # None: the default, 3 × the AFM noise in the band


class Query(BaseModel):
    objective: Literal["roughness", "stiffness", "composition"]
    feature: Literal["region", "domain", "filament"] | None = None
    material: Material | None = None
    relief: Relief | None = None
    element: str | None = None  # required with 'composition' and forbidden without it
    high_resolution: bool = False  # the objective measurement at the tip step; the plan does not change
    budget_s: float | None = Field(None, gt=0)  # None: no limit

    @model_validator(mode="after")
    def _element_only_with_composition(self) -> "Query":
        if (self.objective == "composition") != (self.element is not None):
            raise ValueError("the element comes with the 'composition' objective, and only with it")
        return self


QUERY_SCHEMA = Query.model_json_schema()

_ELEMENTS = {e.lower(): e for e in ("Cu", "Zn", "Nb", "Sn", "Ta")}
_ELEMENT_PATTERN = "(" + "|".join(_ELEMENTS) + ")"
_NUMBER_PATTERN = r"(\d+(?:[.,]\d+)?)"  # comma or decimal point
_SECONDS = {"s": 1.0, "min": 60.0, "h": 3600.0}


def _number(text: str) -> float:
    return float(text.replace(",", "."))


# (query field, pattern in normalized text, field value from the match); a field accepts only one value
_RULES = [
    ("material", rf"\bric[oa]s? em {_ELEMENT_PATTERN}\b", lambda m: f"{_ELEMENTS[m[1]]}-rich"),
    ("material", rf"\b{_ELEMENT_PATTERN} rich\b", lambda m: f"{_ELEMENTS[m[1]]}-rich"),
    ("material", r"\b(?:maci[oa]s?|soft)\b", lambda m: "soft"),
    ("material", r"\b(?:rigid[oa]s?|stiff|rigid|hard)\b", lambda m: "stiff"),
    ("feature", r"\b(?:regiao|regioes|regions?)\b", lambda m: "region"),
    ("feature", r"\b(?:dominios?|domains?)\b", lambda m: "domain"),
    ("feature", r"\b(?:filamentos?|filaments?)\b", lambda m: "filament"),
    ("relief", r"\b(?:relevo notavel|notable (?:surface )?relief)\b", lambda m: None),
    ("relief", rf"\b(?:relief (?:above|over)) {_NUMBER_PATTERN} nm\b", lambda m: _number(m[1])),
    ("objective", r"\b(?:medir (?:a )?rugosidade|measure (?:the )?roughness)\b", lambda m: ("roughness", None)),
    ("objective", r"\b(?:medir (?:a )?rigidez|measure (?:the )?stiffness)\b", lambda m: ("stiffness", None)),
    ("objective", rf"\b(?:mapear|map) {_ELEMENT_PATTERN}\b", lambda m: ("composition", _ELEMENTS[m[1]])),
    ("high_resolution", r"\b(?:em alta resolucao|(?:in|at) high resolution)\b", lambda m: True),
    ("budget_s", rf"\b(?:em|in|within) {_NUMBER_PATTERN} ?(s|min|h)\b", lambda m: _number(m[1]) * _SECONDS[m[2]]),
]
VOCABULARY: dict[str, list[str]] = {
    field_name: [p for c, p, _ in _RULES if c == field_name] for field_name in dict.fromkeys(c for c, _, _ in _RULES)
}


def _normalize(text: str) -> str:
    """Lowercase, without accents (NFKD without the marks), and hyphen as space: 'Cu-rich' becomes 'cu rich'."""
    without_marks = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    return without_marks.replace("-", " ")


def interpret(c: Query, rule: str | None = "3 × noise") -> str:
    """The request in English, field by field, for the user to check before executing.

    `rule` is the relief rule, with the names from `plan.plan_stage`, and None when none applies. The parser does not
    know the sample and cites the default rule; the plan rewrites the text with the rule it applied."""
    band = f"RMS in the band from {format_number(BAND_UM[0], 2)} to {format_number(BAND_UM[1], 1)} µm"
    if c.relief is None:
        relief = "no predicate"
    elif rule is None:
        relief = "requested, but no rule applies to the sample"
    elif c.relief.min_rms_nm is not None:
        relief = f"{band} above {format_number(c.relief.min_rms_nm, 2)} nm"
    elif rule == "relative":
        relief = (
            f"{band} above the rest of the field, by the relative rule: robust z of the log RMS greater than "
            f"{format_number(Z_RELIEF, 0)}"
        )
    else:
        relief = f"{band} above the default, {format_number(NOISE_FACTOR, 0)} × the AFM noise"
    field_names = {
        "feature": c.feature or "no predicate",
        "material": c.material.class_name if c.material else "no predicate",
        "relief": relief,
        "objective": c.objective if c.element is None else f"{c.objective} of {c.element}",
        "high resolution": "yes" if c.high_resolution else "no",
        "budget": "no limit" if c.budget_s is None else f"{format_number(c.budget_s, 0)} s",
    }
    return "; ".join(f"{field_name}: {value}" for field_name, value in field_names.items())


def parse_request(text: str) -> tuple[Query, str]:
    """The query and its interpretation. ValueError without an objective in the vocabulary
    or with two distinct values in a field.

    The parser does not know the sample classes: the plan checks the requested class."""
    finding, excerpt = {}, {}  # the value of each field and the excerpt of the normalized request that produced it
    for field_name, pattern, value in _RULES:
        for m in re.finditer(pattern, _normalize(text)):
            v = value(m)
            if field_name in finding and finding[field_name] != v:
                raise ValueError(
                    f"the field {field_name} received two values in the request: '{excerpt[field_name]}' and '{m[0]}'"
                )
            finding[field_name], excerpt[field_name] = v, m[0]
    if "objective" not in finding:
        raise ValueError(f"the request has no objective in the vocabulary; the patterns for each field: {VOCABULARY}")
    objective, element = finding["objective"]
    c = Query(
        objective=objective,
        element=element,
        feature=finding.get("feature"),
        material=Material(class_name=finding["material"]) if "material" in finding else None,
        relief=Relief(min_rms_nm=finding["relief"]) if "relief" in finding else None,
        high_resolution=finding.get("high_resolution", False),
        budget_s=finding.get("budget_s"),
    )
    return c, interpret(c)
