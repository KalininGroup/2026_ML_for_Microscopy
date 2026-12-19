"""The hypothesis card an agent submits before each try, and the verdict code gives after it.

The model predicts; code judges. A prediction inside B0's seed noise is "inconclusive",
never "confirmed" (noise = 2 x B0 std, the same rule the report uses).
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

from mh3.config import SEARCH_SPACE, parse_setting

Metric = Literal["iou_martensite", "iou_ferrite", "miou", "precision_martensite", "recall_martensite",
                 "frac_mae_pp", "boundary_err_rate", "interior_err_rate", "small_regions_missed",
                 "false_regions"]


class SettingChange(BaseModel):
    key: Literal[tuple(SEARCH_SPACE)]  # type: ignore[valid-type]
    value: str | int | float = Field(description="one option from the menu, as in the menu, e.g. 0.001 or flips")


class EvidenceItem(BaseModel):
    passage: str = Field(description="passage id exactly as read_paper returned it, e.g. W123/P12")
    quote: str = Field(description="words copied verbatim from that passage")
    supports: str = Field(description="the menu setting this quote supports, e.g. lr")
    expect: str = Field(description="what this passage makes you expect for this try")


class HypothesisCard(BaseModel):
    """One try. Fill every field; the run starts only after code has checked it."""
    changes: list[SettingChange] = Field(description="menu settings to change from the current best configuration")
    hypothesis: str = Field(description="If [change], then [effect on the metric], because [mechanism].")
    metric: Metric = Field(description="the one score this try is meant to move")
    direction: Literal["up", "down"]
    expected_size: float = Field(description="expected absolute change of that score, e.g. 0.01 for IoU, 0.5 for pp")
    falsified_if: str = Field(description="the result that would show the hypothesis is wrong")
    evidence: list[EvidenceItem] = Field(default_factory=list, description="empty if the idea is own reasoning")
    own_reasoning: Optional[str] = Field(default=None, description="the reasoning, when no passage supports it")


class Critique(BaseModel):
    verdict: Literal["go", "revise"]
    issues: list[str] = Field(default_factory=list, description="method problems only; empty for go")


class Analysis(BaseModel):
    observations: list[str] = Field(description="what the numbers show, each with the number it rests on")
    candidate_causes: list[str] = Field(description="ranked; each with evidence for and against")
    next_question: str = Field(description="the open question the next try should answer")


def card_config(card: HypothesisCard, base: dict) -> tuple[dict, dict]:
    """Apply the card's changes to base. Returns (change, config). Raises ValueError outside the menu."""
    change = dict(parse_setting(f"{c.key}={c.value}") for c in card.changes)
    return change, {**base, **change}


def verdict(card: dict, before: dict, after: dict, noise: dict) -> dict:
    """confirmed / refuted / inconclusive for the card's own prediction. Pure code, no LLM."""
    m = card["metric"]
    if not after or m not in after or m not in before:
        return {"metric": m, "verdict": "no result"}
    delta = float(after[m]) - float(before[m])
    band = float(noise.get(m, 0.0))
    if abs(delta) <= band:
        v = "inconclusive"  # cannot be told apart from seed noise
    elif (delta > 0) == (card["direction"] == "up"):
        v = "confirmed"
    else:
        v = "refuted"
    return {"metric": m, "delta": round(delta, 6), "noise_band": round(band, 6),
            "expected": card["expected_size"], "verdict": v}
