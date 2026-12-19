"""The hypothesis card an agent submits before each try, and the verdict code gives after it.

The model predicts; code judges. A prediction inside B0's seed noise is "inconclusive",
never "confirmed" (noise = 2 x B0 std, the same rule the report uses).
"""

import math
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field

from mh3.config import KEEP_MAX_FRAC_MAE_WORSE_PP, KEEP_MIN_IOU_GAIN, SEARCH_SPACE, parse_setting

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


# Loop v2 (v3 harness) card. HypothesisCard above stays the v1 schema of submit_card (loop.py), unchanged.
class SettingChangeV3(SettingChange):
    value: str | int | float = Field(description="one option from the menu, written as in the menu")


class EvidenceItemV3(EvidenceItem):
    supports: str = Field(description="the menu setting this quote supports, by its name in the menu")


class CardV3(HypothesisCard):
    """One card for one run. Fill every field; code checks it before a reviewer sees it."""
    changes: list[SettingChangeV3] = Field(description="menu settings to change from the current best configuration")
    expected_size: float = Field(description="expected absolute change of that score, in the score's own unit "
                                              "(IoU as a fraction, fraction error in pp)")
    # allow_inf_nan=False: "nan" or "inf" is refused by the schema, so the threshold rule only sees real numbers
    expected_iou_gain: float = Field(allow_inf_nan=False, description="expected change of martensite IoU against the "
                                                                      "current reference, as you believe it")
    evidence: list[EvidenceItemV3] = Field(default_factory=list, description="empty if the idea is own reasoning")
    interactions: Optional[str] = Field(default=None, description="required when the card changes more than one "
                                                                  "setting: how the changes could interact")
    outside_menu: list[str] = Field(default_factory=list, description="ideas you would try that the menu does not offer")


class Critique(BaseModel):
    verdict: Literal["go", "revise"]
    issues: list[str] = Field(default_factory=list, description="method problems only; empty for go")


class AnalysisV1(BaseModel):
    """The analyst's answer in loop v1 (loop.py), unchanged so v1.x reproduces its runs."""
    observations: list[str] = Field(description="what the numbers show, each with the number it rests on")
    candidate_causes: list[str] = Field(description="ranked; each with evidence for and against")
    next_question: str = Field(description="the open question the next try should answer")


class CardSet(BaseModel):
    """Two or three cards for one run. Code checks every card, then a reviewer picks one to run."""
    cards: list[CardV3] = Field(min_length=2, max_length=3,
                                        description="two or three cards for this run; a reviewer picks one to run")
    strategy_notes: str = Field(description="how the cards differ in strategy")


class CardReview(BaseModel):
    """The critic's ranking of a card set. Check it with review_problems() before acting on it."""
    choice: int = Field(ge=-1, description="index of the card to run, or -1 for none")
    verdict: Literal["go", "revise"]
    issues: list[str] = Field(default_factory=list, description="method problems only, one sentence each, "
                                                                "naming the card index")
    ranking_reason: str = Field(description="why the chosen card ranks above the others")


def review_problems(review: CardReview, n_cards: int, allow_none: bool = True) -> list[str]:
    """Consistency of a CardReview with the n_cards the critic was shown. Empty list = usable.

    go needs 0 <= choice < n_cards (a go without a runnable card is never approval). revise may carry
    -1 (no card is close) or a valid index (the card closest to ready); nothing runs on revise either way.
    The messages are written for the critic, so the loop can return them from submit_review.
    allow_none=False (a revision was already used in this try): choice -1 is refused, the review must pick.
    """
    last = n_cards - 1
    if review.verdict == "go" and not 0 <= review.choice < n_cards:
        if n_cards < 1:
            return ["no card was shown, so go is not possible: answer revise with choice -1"]
        return [f"go needs choice set to the index of one shown card, from 0 to {last}"]
    if not allow_none and review.choice == -1 and n_cards >= 1:
        return ["you already asked for a revision once: pick the card closest to ready"]
    if review.verdict == "revise" and not -1 <= review.choice < n_cards:
        return [f"revise needs choice set to -1 or to the index of one shown card, from 0 to {last}"]
    return []


class Analysis(BaseModel):
    """The analyst's answer in loop v2: errors, not settings (E4)."""
    observations: list[str] = Field(description="what the numbers show, each with the number it rests on")
    candidate_causes: list[str] = Field(description="ranked; each with evidence for and against")
    open_question: str = Field(description="the open question about the errors; name no setting")


class Finding(BaseModel):
    passage: str = Field(description="passage id exactly as read_paper returned it, e.g. W123/P12")
    quote: str = Field(description="words copied verbatim from that passage")
    claim: str = Field(description="what the passage shows, in one sentence of your own")


class Findings(BaseModel):
    """What the researcher hands back. Code checks every quote against its passage."""
    claims: list[Finding] = Field(default_factory=list, description="claims, each resting on one quote")
    open: list[str] = Field(default_factory=list, description="questions the papers you read do not answer")


PASSAGE_ID = re.compile(r"\bW\d+/P\d+\b")


def keep_rule_line() -> str:
    """The keep rule as numbers from mh3.config, worded as keep_change() applies it (C5).

    keep_change rejects when gain < KEEP_MIN_IOU_GAIN or worse > KEEP_MAX_FRAC_MAE_WORSE_PP, so the
    gain counts from exactly the threshold ("at least") and the fraction error up to exactly the limit
    ("at most"). The loop passes the current reference: the best kept run, or the B0 mean before any keep.
    """
    return (f"Keep rule: a run is kept only when its martensite IoU is at least +{KEEP_MIN_IOU_GAIN:g} above the "
            f"reference and its martensite fraction error (frac_mae_pp) is at most {KEEP_MAX_FRAC_MAE_WORSE_PP:g} pp "
            f"worse than the reference. The reference is the best kept run, or the B0 mean over seeds while no run "
            f"is kept.")


def card_rule_problems(card: CardV3) -> list[str]:
    """Task 9 code checks on one card (E2, E3, E5). Pure: no menu, logbook or literature lookups.

    - expected_iou_gain below KEEP_MIN_IOU_GAIN, NaN or infinite: the card cannot be kept. Exactly the
      threshold passes, the same comparison keep_change() makes on the real gain.
    - more than one entry in changes (counted as listed, so the same key twice also counts) and
      interactions missing or blank.
    - every distinct passage id (W<n>/P<n>) in hypothesis, then own_reasoning, that no evidence item
      cites. Ids are compared exactly after stripping spaces from evidence[i].passage, case sensitive.
    """
    problems = []
    gain = card.expected_iou_gain
    if not math.isfinite(gain) or gain < KEEP_MIN_IOU_GAIN:
        problems.append(f"this card expects less than the keep threshold (+{KEEP_MIN_IOU_GAIN:g} IoU): "
                        f"it cannot be kept")
    if len(card.changes) > 1 and not (card.interactions or "").strip():
        problems.append("several changes: say how they could interact")
    cited = {e.passage.strip() for e in card.evidence}
    used = PASSAGE_ID.findall(f"{card.hypothesis or ''}\n{card.own_reasoning or ''}")
    for pid in dict.fromkeys(used):  # distinct, in order of appearance
        if pid not in cited:
            problems.append(f"passage {pid} is used but not cited in evidence")
    return problems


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
