"""Card rules that code checks before a run (Task 9) and the card set and review schemas (Task 10).

Pure pydantic and plain functions: no model, no GPU, no network.
"""

import json
import math

import pytest

from mh3.agent.card import CardV3, HypothesisCard, card_rule_problems, keep_rule_line
from mh3.config import KEEP_MAX_FRAC_MAE_WORSE_PP, KEEP_MIN_IOU_GAIN


def card(**over):
    base = {"changes": [{"key": "lr", "value": "0.001"}],
            "hypothesis": "If lr goes down, IoU goes up, because steps are smaller.",
            "metric": "iou_martensite", "direction": "up", "expected_size": 0.01, "expected_iou_gain": 0.01,
            "falsified_if": "IoU does not rise", "own_reasoning": "smaller steps"}
    return {**base, **over}


def problems(**over):
    return card_rule_problems(CardV3(**card(**over)))


def ev(passage):
    return {"passage": passage, "quote": "q", "supports": "lr", "expect": "up"}


TWO = [{"key": "lr", "value": "0.001"}, {"key": "crop", "value": 256}]


# ---------------------------------------------------------------- Task 9: the threshold rule

def test_valid_card_has_no_problems():
    assert problems() == []


def test_below_threshold_rejected():
    out = problems(expected_iou_gain=0.004)
    assert out == ["this card expects less than the keep threshold (+0.005 IoU): it cannot be kept"]


def test_exactly_at_threshold_passes():
    assert problems(expected_iou_gain=KEEP_MIN_IOU_GAIN) == []
    assert problems(expected_iou_gain=0.005) == []


def test_just_below_threshold_rejected():
    assert len(problems(expected_iou_gain=0.0049999999)) == 1


@pytest.mark.parametrize("gain", [-0.01, 0.0])
def test_zero_or_negative_gain_rejected(gain):
    assert any("keep threshold" in p for p in problems(expected_iou_gain=gain))


@pytest.mark.parametrize("gain", ["nan", "inf", "-inf", math.nan, math.inf])
def test_nan_and_inf_refused_by_schema(gain):
    with pytest.raises(ValueError):
        CardV3(**card(expected_iou_gain=gain))


def test_non_finite_gain_fails_the_rule_even_without_validation():
    # model_construct skips validation; the rule still never lets NaN or inf through
    for gain in (math.nan, math.inf):
        c = CardV3.model_construct(**{**card(expected_iou_gain=gain), "changes": [], "evidence": []})
        assert any("keep threshold" in p for p in card_rule_problems(c))


def test_expected_iou_gain_is_required():
    raw = card()
    del raw["expected_iou_gain"]
    with pytest.raises(ValueError):
        CardV3(**raw)


# ---------------------------------------------------------------- Task 9: several changes need interactions

def test_two_changes_without_interactions_rejected():
    assert problems(changes=TWO) == ["several changes: say how they could interact"]


@pytest.mark.parametrize("blank", ["", "   \n"])
def test_two_changes_with_blank_interactions_rejected(blank):
    assert problems(changes=TWO, interactions=blank) == ["several changes: say how they could interact"]


def test_two_changes_with_interactions_pass():
    assert problems(changes=TWO, interactions="a smaller crop gives more steps per epoch at the same lr") == []


def test_one_change_needs_no_interactions():
    assert problems(interactions=None) == []


def test_same_key_twice_counts_as_two_changes():
    # the plan's rule is len(changes) > 1; a repeated key is not merged here
    same = [{"key": "lr", "value": "0.001"}, {"key": "lr", "value": "0.0001"}]
    assert problems(changes=same) == ["several changes: say how they could interact"]


# ---------------------------------------------------------------- Task 9: every passage used is cited

def test_uncited_passage_in_own_reasoning_rejected():
    assert problems(own_reasoning="W1/P2 says smaller steps help") == [
        "passage W1/P2 is used but not cited in evidence"]


def test_uncited_passage_in_hypothesis_rejected():
    out = problems(hypothesis="If lr goes down, IoU goes up, because W12/P345 reports it.")
    assert out == ["passage W12/P345 is used but not cited in evidence"]


def test_cited_passage_passes():
    assert problems(own_reasoning="W1/P2 says smaller steps help", evidence=[ev("W1/P2")]) == []


def test_cited_passage_with_spaces_passes():
    assert problems(own_reasoning="see W1/P2", evidence=[ev(" W1/P2 ")]) == []


def test_two_distinct_uncited_ids_give_two_problems_in_order():
    out = problems(hypothesis="If lr goes down (W3/P1), IoU goes up.",
                   own_reasoning="W1/P2 and again W3/P1, also W1/P2.")
    assert out == ["passage W3/P1 is used but not cited in evidence",
                   "passage W1/P2 is used but not cited in evidence"]


def test_longer_id_is_not_the_shorter_one():
    # W1/P23 cited does not cover W1/P2, and W1/P2 cited does not cover W1/P23
    assert problems(own_reasoning="W1/P2", evidence=[ev("W1/P23")]) == [
        "passage W1/P2 is used but not cited in evidence"]
    assert problems(own_reasoning="W1/P23", evidence=[ev("W1/P2")]) == [
        "passage W1/P23 is used but not cited in evidence"]


def test_all_three_rules_reported_together():
    out = problems(expected_iou_gain=0.0, changes=TWO, own_reasoning="W1/P2")
    assert len(out) == 3 and "keep threshold" in out[0] and "interact" in out[1] and "W1/P2" in out[2]


# ---------------------------------------------------------------- Task 9: ideas outside the menu, keep rule line

def test_outside_menu_defaults_to_empty_list():
    a, b = CardV3(**card()), CardV3(**card())
    assert a.outside_menu == [] and a.interactions is None
    a.outside_menu.append("x")
    assert b.outside_menu == []  # no shared default list


def test_outside_menu_kept():
    c = CardV3(**card(outside_menu=["flips and scale without brightness"]))
    assert c.model_dump()["outside_menu"] == ["flips and scale without brightness"]


def test_new_fields_have_agent_facing_descriptions():
    props = CardV3.model_json_schema()["properties"]
    assert props["expected_iou_gain"]["description"] == (
        "expected change of martensite IoU against the current reference, as you believe it")
    assert props["interactions"]["description"] == (
        "required when the card changes more than one setting: how the changes could interact")
    assert props["outside_menu"]["description"] == "ideas you would try that the menu does not offer"
    assert "expected_iou_gain" in CardV3.model_json_schema()["required"]


def test_keep_rule_line_has_both_numbers():
    line = keep_rule_line()
    assert "+0.005" in line and "0.5 pp" in line
    assert f"+{KEEP_MIN_IOU_GAIN:g}" in line and f"{KEEP_MAX_FRAC_MAE_WORSE_PP:g} pp" in line
    assert " - " not in line and "\u2013" not in line and "\u2014" not in line


# ---------------------------------------------------------------- Task 10: card set and review schemas

from mh3.agent.card import CardReview, CardSet, review_problems  # noqa: E402


def cardset_tool(seen):
    from langchain_core.tools import StructuredTool

    def run_experiment(**kw):
        seen.append(CardSet(**kw))
        return "ran"
    return StructuredTool.from_function(run_experiment, name="run_experiment", args_schema=CardSet,
                                        description="Run one of two or three cards.")


def cards(n):
    return [card(changes=[{"key": "lr", "value": lr}]) for lr in ["0.001", "0.0001", "0.0003", "0.001"][:n]]


@pytest.mark.parametrize("n", [2, 3])
def test_cardset_takes_two_or_three_cards(n):
    s = CardSet(cards=cards(n), strategy_notes="different learning rates")
    assert len(s.cards) == n and all(isinstance(c, CardV3) for c in s.cards)


def test_cardset_tool_roundtrip():
    seen = []
    out = cardset_tool(seen).invoke({"cards": cards(2), "strategy_notes": "two learning rates"})
    assert out == "ran" and len(seen) == 1
    assert [c.changes[0].value for c in seen[0].cards] == ["0.001", "0.0001"]
    assert seen[0].cards[1].expected_iou_gain == 0.01 and seen[0].strategy_notes == "two learning rates"


def test_single_card_refused_by_schema():
    from pydantic import ValidationError
    seen = []
    with pytest.raises(ValidationError) as e:
        cardset_tool(seen).invoke({"cards": cards(1), "strategy_notes": "x"})
    assert seen == [] and "cards" in str(e.value) and "at least 2 items" in str(e.value)


def test_four_cards_refused_by_schema():
    from pydantic import ValidationError
    seen = []
    with pytest.raises(ValidationError) as e:
        cardset_tool(seen).invoke({"cards": cards(4), "strategy_notes": "x"})
    assert seen == [] and "cards" in str(e.value) and "at most 3 items" in str(e.value)


def test_cardset_schema_given_to_the_model_is_inlined():
    """The model gets nested card objects with the list bounds; no $ref left for the provider to resolve."""
    from langchain_core.utils.function_calling import convert_to_openai_tool
    spec = convert_to_openai_tool(cardset_tool([]))["function"]["parameters"]
    text = json.dumps(spec)
    assert "$ref" not in text and "$defs" not in text
    cards_spec = spec["properties"]["cards"]
    assert cards_spec["minItems"] == 2 and cards_spec["maxItems"] == 3
    item = cards_spec["items"]
    assert "expected_iou_gain" in item["required"] and "changes" in item["properties"]
    assert item["properties"]["changes"]["items"]["properties"]["key"]["enum"]
    assert sorted(spec["required"]) == ["cards", "strategy_notes"]


def test_schema_error_goes_back_to_the_agent_as_a_tool_message():
    """In create_agent (LangChain 1.7, langgraph ToolNode) a schema error is not raised: the model gets it
    as a ToolMessage with status error and can try again. The tool function never runs."""
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, ToolMessage

    class Fake(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self

    one = AIMessage(content="", tool_calls=[{"name": "run_experiment", "id": "c0", "type": "tool_call",
                                             "args": {"cards": cards(1), "strategy_notes": "x"}}])
    seen = []
    agent = create_agent(Fake(messages=iter([one, AIMessage(content="stop")])), [cardset_tool(seen)])
    msgs = agent.invoke({"messages": [{"role": "user", "content": "go"}]})["messages"]
    tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
    assert seen == [] and len(tool_msgs) == 1 and tool_msgs[0].status == "error"
    assert "Error invoking tool 'run_experiment'" in tool_msgs[0].content
    assert "at least 2 items" in tool_msgs[0].content


def review(**over):
    return CardReview(**{"choice": 0, "verdict": "go", "issues": [], "ranking_reason": "clearest test", **over})


def test_card_review_fields():
    r = CardReview(choice=1, verdict="go", ranking_reason="r")
    assert r.issues == []
    with pytest.raises(ValueError):
        CardReview(choice=0, verdict="maybe", ranking_reason="r")
    with pytest.raises(ValueError):
        CardReview(choice=-2, verdict="revise", ranking_reason="r")
    with pytest.raises(ValueError):
        CardReview(choice=0, verdict="go")  # ranking_reason is required


@pytest.mark.parametrize("choice", [0, 1, 2])
def test_go_with_shown_card_is_usable(choice):
    assert review_problems(review(choice=choice), 3) == []


@pytest.mark.parametrize("choice,n", [(-1, 3), (3, 3), (2, 2), (0, 0)])
def test_go_without_a_shown_card_is_not_approval(choice, n):
    assert review_problems(review(choice=choice), n) != []


@pytest.mark.parametrize("choice", [-1, 0, 1])
def test_revise_may_name_no_card_or_a_shown_card(choice):
    assert review_problems(review(verdict="revise", choice=choice), 2) == []


def test_revise_with_unknown_card_is_a_problem():
    assert review_problems(review(verdict="revise", choice=2), 2) != []


def test_critic_skill_is_v3_and_has_no_digits_or_dashes():
    from pathlib import Path
    import mh3.agent
    text = (Path(mh3.agent.__file__).parent / "skills" / "critic.md").read_text(encoding="utf-8")
    for word in ("two or three", "choice", "verdict", "issues", "ranking_reason", "interact", "keep rule"):
        assert word in text
    assert not any(ch.isdigit() for ch in text)  # menu numbers and keep numbers come from the prompt
    assert " - " not in text and "\u2013" not in text and "\u2014" not in text


# ---------------------------------------------------------------- leakage: field descriptions are agent-facing

def _menu_words():
    """Every menu option string except none, and the float options in their written forms."""
    from mh3.config import SEARCH_SPACE
    words = set()
    for options in SEARCH_SPACE.values():
        for o in options:
            if isinstance(o, str) and o != "none":
                words.add(o)
            elif isinstance(o, float):
                words |= {repr(o), f"{o:g}", f"{o:f}".rstrip("0"), f"{o:.0e}"}
    return words


def _descriptions(schema):
    out = [schema.get("description", "")]
    for d in [schema, *schema.get("$defs", {}).values()]:
        out += [d.get("description", "")] + [p.get("description", "") for p in d.get("properties", {}).values()]
    return [t for t in out if t]


def test_float_forms_cover_the_written_learning_rates():
    assert {"0.001", "1e-03", "0.0003", "3e-04"} <= _menu_words()


@pytest.mark.parametrize("model", ["SettingChangeV3", "EvidenceItemV3", "CardV3", "CardSet", "CardReview"])
def test_no_menu_option_in_field_descriptions(model):
    import re
    import mh3.agent.card as card_mod
    texts = _descriptions(getattr(card_mod, model).model_json_schema())
    assert texts
    for text in texts:
        for word in _menu_words():
            assert not re.search(rf"(?<![\w.+-]){re.escape(word)}(?![\w+-]|\.\d)", text), (model, word, text)


# ---------------------------------------------------------------- review fixes: v1 card unchanged, bounded revise


def test_v1_card_schema_unchanged():
    """HypothesisCard is the args_schema of v1 submit_card (loop.py): no v3 field, the v1 descriptions."""
    props = HypothesisCard.model_json_schema()["properties"]
    assert "expected_iou_gain" not in props and "interactions" not in props and "outside_menu" not in props
    assert "expected_iou_gain" not in HypothesisCard.model_json_schema().get("required", [])
    HypothesisCard(**{k: v for k, v in card().items() if k != "expected_iou_gain"})  # a v1 card validates


def test_review_must_pick_after_one_revision():
    none = CardReview(choice=-1, verdict="revise", ranking_reason="none is close")
    assert review_problems(none, 2) == []
    assert review_problems(none, 2, allow_none=False) == [
        "you already asked for a revision once: pick the card closest to ready"]
    assert review_problems(CardReview(choice=1, verdict="revise", ranking_reason="r"), 2, allow_none=False) == []
