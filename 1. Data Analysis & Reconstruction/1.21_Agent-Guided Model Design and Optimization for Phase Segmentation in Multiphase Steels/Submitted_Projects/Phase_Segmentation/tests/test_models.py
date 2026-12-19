"""Router (model choice per role) and UsageMeter (cost per call) on their own: no API key, no network."""

import json
import uuid

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from mh3.agent.models import LADDER, Router, UsageMeter


def meter_with(rows):
    m = UsageMeter()
    m.calls.extend(rows)
    return m


def row(role, model, tin=100, tout=10, cost=0.001, seconds=1.0, error=None):
    if error:
        return {"role": role, "model": model, "seconds": seconds, "error": error}
    return {"role": role, "model": model, "seconds": seconds, "tokens_in": tin, "tokens_out": tout,
            "cache_read": 0, "cost_usd": cost}


# ---------------------------------------------------------------- Router.choose (Task 12, F1)

def test_choose_sets_next_model():
    r = Router("B3")
    assert r.pick("researcher") == "claude-sonnet-5-5"  # B3_DEFAULTS stay the starting point
    reply = r.choose("researcher", "claude-opus-5-5", "stopped after 2 calls twice")
    assert "claude-opus-5-5" in reply and "researcher" in reply
    assert r.pick("researcher") == "claude-opus-5-5"
    chosen = [e for e in r.log if e.get("by") == "main agent"]
    assert chosen and chosen[0] == {"role": "researcher", "model": "claude-opus-5-5",
                                    "why": "stopped after 2 calls twice", "by": "main agent",
                                    "time": chosen[0]["time"]}
    # the pick that follows says where the model came from and repeats the reason
    assert r.log[-1]["by"] == "main agent" and "main agent" in r.log[-1]["why"]
    assert "stopped after 2 calls twice" in r.log[-1]["why"]
    assert r.pick("critic") == "claude-sonnet-5-5"  # other roles keep their model


def test_choose_replaces_user_choice_and_escalation_applies_on_top():
    r = Router("B3", role_models={"analyst": "claude-opus-5-5"})
    r.failed("analyst")
    r.choose("analyst", "claude-haiku-5-5", "routine numbers")
    assert r.pick("analyst") == "claude-haiku-5-5"  # a choice resets the failure streak
    r.failed("analyst")
    assert r.pick("analyst") == "claude-sonnet-5-5"  # one step up after a failure, as for any start model
    assert "routine numbers" in r.log[-1]["why"] and "escalated" in r.log[-1]["why"]
    assert r.log[-1].get("by") != "main agent"  # the model used is no longer the one the agent chose
    r.succeeded("analyst")
    assert r.pick("analyst") == "claude-haiku-5-5"


def test_b2_choose_refused():
    r = Router("B2")
    reply = r.choose("researcher", "claude-haiku-5-5", "cheaper")
    assert "B2 uses one model for every role" in reply
    assert r.pick("researcher") == "claude-opus-5-5" and not any(e.get("by") for e in r.log)


def test_choose_unknown_model_refused():
    r = Router("B3")
    reply = r.choose("critic", "gpt-9", "a second view")
    assert "gpt-9" in reply and all(m in reply for m in LADDER)
    assert r.pick("critic") == "claude-sonnet-5-5" and len(r.log) == 1


def test_choose_main_refused():
    r = Router("B3")
    reply = r.choose("main", "claude-haiku-5-5", "save money")
    assert "main" in reply and r.pick("main") == "claude-opus-5-5"
    assert "Unknown role" in r.choose("reviewer", "claude-haiku-5-5", "x")
    assert "reason" in r.choose("critic", "claude-haiku-5-5", "  ")
    assert not any(e.get("by") for e in r.log)


@pytest.mark.parametrize("args", [("main", "claude-haiku-5-5", "x"), ("critic", "gpt-9", "x"),
                                  ("reviewer", "claude-haiku-5-5", "x"), ("critic", "claude-haiku-5-5", ""),
                                  ("critic", "claude-haiku-5-5", "ok")])
def test_choose_replies_are_plain(args):
    for track in ("B2", "B3"):
        reply = Router(track).choose(*args)
        assert reply and " - " not in reply and "—" not in reply and "–" not in reply
        assert not any(w in reply.lower() for w in ("better", "worse", "best", "good", "bad", "cheap", "strong"))


# ---------------------------------------------------------------- Router.stats (Task 12, F1)

def fake_rows():
    return [row("researcher", "claude-sonnet-5-5", 100, 10, 0.0012, 2.0),
            row("researcher", "claude-sonnet-5-5", 200, 20, 0.0024, 3.0),
            row("researcher", "claude-sonnet-5-5", error="RateLimitError: 429", seconds=0.5),
            row("researcher", "claude-opus-5-5", 300, 30, 0.0018, 4.0),
            row("critic", "claude-sonnet-5-5", 50, 5, 0.0001, 1.0),
            row("main", "claude-opus-5-5", 1000, 100, 0.006, 5.0)]


def test_stats_counts():
    r = Router("B3", meter=meter_with(fake_rows()))
    r.note("researcher", "claude-sonnet-5-5", calls_used=2, limit=10)
    r.note("researcher", "claude-sonnet-5-5", calls_used=2, limit=10)
    r.note("critic", "claude-sonnet-5-5", rejected_cards=1, calls_used=1, limit=3)
    s = r.stats()
    son = s["researcher"]["claude-sonnet-5-5"]
    assert son == {"calls": 3, "errors": 1, "rejected_cards": 0, "tokens": 330, "seconds": 5.5,
                   "cost_usd": pytest.approx(0.0036), "calls_used_of_limit": ["2/10", "2/10"]}
    assert s["researcher"]["claude-opus-5-5"]["calls"] == 1 and s["researcher"]["claude-opus-5-5"]["tokens"] == 330
    assert s["researcher"]["claude-opus-5-5"]["calls_used_of_limit"] == []
    assert s["critic"]["claude-sonnet-5-5"]["rejected_cards"] == 1
    assert s["critic"]["claude-sonnet-5-5"]["calls_used_of_limit"] == ["1/3"]
    assert s["main"]["claude-opus-5-5"]["cost_usd"] == pytest.approx(0.006)


def test_note_defaults_to_last_picked_model():
    r = Router("B3", meter=UsageMeter())
    r.pick("analyst")
    r.note("analyst", rejected_cards=2)
    assert r.stats() == {"analyst": {"claude-haiku-5-5": {"calls": 0, "errors": 0, "rejected_cards": 2, "tokens": 0,
                                                          "seconds": 0.0, "cost_usd": 0.0,
                                                          "calls_used_of_limit": []}}}


def test_stats_without_meter_uses_counters_only():
    r = Router("B3")
    r.note("critic", "claude-sonnet-5-5", calls_used=3, limit=3)
    assert r.stats()["critic"]["claude-sonnet-5-5"]["calls_used_of_limit"] == ["3/3"]


def _all_keys_and_strings(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _all_keys_and_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _all_keys_and_strings(v)
    elif isinstance(obj, str):
        yield obj


def test_stats_have_no_scores():
    rows = fake_rows()
    rows[0]["iou_martensite"] = 0.81  # even if a row carried a score, stats must not pass it on
    r = Router("B3", meter=meter_with(rows))
    r.note("researcher", "claude-sonnet-5-5", rejected_cards=1, calls_used=2, limit=10)
    words = [w.lower() for w in _all_keys_and_strings(r.stats())]
    assert words and not any(bad in w for w in words for bad in ("iou", "score", "frac_mae", "val"))


# ---------------------------------------------------------------- UsageMeter steps and images (Task 14, G3)

PNG = "iVBORw0KGgo="


def result(tin, tout, model="claude-sonnet-5-5"):
    msg = AIMessage(content="ok", usage_metadata={"input_tokens": tin, "output_tokens": tout,
                                                  "total_tokens": tin + tout},
                    response_metadata={"model_name": model})
    return LLMResult(generations=[[ChatGeneration(message=msg)]])


def fake_call(meter, metadata, tin=1000, tout=100, model="claude-sonnet-5-5", messages=None, error=None):
    rid = uuid.uuid4()
    meter.on_chat_model_start({}, messages or [[HumanMessage(content="hi")]], run_id=rid,
                              metadata={**metadata, "ls_model_name": model})
    if error:
        meter.on_llm_error(error, run_id=rid)
    else:
        meter.on_llm_end(result(tin, tout, model), run_id=rid)


def test_step_from_metadata():
    m = UsageMeter()
    fake_call(m, {"mh3_role": "researcher", "mh3_step": "research_phase"})
    fake_call(m, {"mh3_role": "main"})  # no step given: the role's usual step
    fake_call(m, {"mh3_role": "analyst"})
    fake_call(m, {})  # nothing known
    fake_call(m, {"mh3_role": "critic", "mh3_step": "critic"}, error=TimeoutError("slow"))
    assert [r["step"] for r in m.calls] == ["research_phase", "propose", "analyse", "?", "critic"]
    assert m.calls[-1]["error"].startswith("TimeoutError") and m.calls[-1]["role"] == "critic"
    assert m.calls[0]["cost_usd"] == pytest.approx((1000 * 2.0 + 100 * 10.0) / 1e6)


def test_images_counted():
    m = UsageMeter()
    img_lc = {"type": "image", "base64": PNG, "mime_type": "image/png"}
    img_url = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}
    img_anthropic = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}}
    msgs = [[HumanMessage(content=[{"type": "text", "text": "two error maps"}, img_lc, img_url]),
             AIMessage(content="looking"),
             ToolMessage(content=[{"type": "text", "text": "map"}, img_anthropic], tool_call_id="t1"),
             HumanMessage(content=[{"type": "tool_result", "tool_use_id": "t2", "content": [img_anthropic]}])]]
    fake_call(m, {"mh3_role": "analyst", "mh3_step": "analyse"}, messages=msgs)
    fake_call(m, {"mh3_role": "analyst", "mh3_step": "analyse"}, messages=msgs, error=ValueError("x"))
    fake_call(m, {"mh3_role": "analyst", "mh3_step": "analyse"})
    assert [r["images"] for r in m.calls] == [4, 4, 0]
    assert m.since(0)["images"] == 8 and m.since(0, by="step")["analyse"]["images"] == 8


def test_since_without_by_is_unchanged():
    m = UsageMeter()
    fake_call(m, {"mh3_role": "main", "mh3_step": "propose"}, 1234, 567, "claude-opus-5-5")
    fake_call(m, {"mh3_role": "critic", "mh3_step": "critic"}, 333, 77)
    fake_call(m, {"mh3_role": "critic", "mh3_step": "critic"}, error=RuntimeError("boom"))
    s = m.since(1)
    assert set(s) == {"calls", "errors", "tokens_in", "tokens_out", "seconds", "cost_usd", "models", "per_call",
                      "images"}
    assert (s["calls"], s["errors"], s["tokens_in"], s["tokens_out"]) == (2, 1, 333, 77)
    assert s["cost_usd"] == round((333 * 2.0 + 77 * 10.0) / 1e6, 5) and s["models"] == ["claude-sonnet-5-5"]
    assert s["per_call"] == m.calls[1:] and isinstance(s["seconds"], float)


def test_since_by_step_sums_to_total():
    m = UsageMeter()
    for i, (role, step) in enumerate([("researcher", "research_phase"), ("main", "propose"),
                                      ("researcher", "research"), ("critic", "critic"), ("analyst", "analyse"),
                                      ("main", "choose_model"), ("main", "propose"), ("critic", "critic")]):
        fake_call(m, {"mh3_role": role, "mh3_step": step}, 1003 + 37 * i, 91 + 13 * i,
                  ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"][i % 3])
    fake_call(m, {"mh3_role": "critic", "mh3_step": "critic"}, error=RuntimeError("boom"))
    total, steps = m.since(0), m.since(0, by="step")
    assert list(steps) == ["research_phase", "propose", "research", "critic", "analyse", "choose_model"]
    assert set(steps["critic"]) == {"calls", "tokens_in", "tokens_out", "seconds", "cost_usd", "images"}
    assert steps["critic"]["calls"] == 3 and steps["propose"]["calls"] == 2
    for k in ("calls", "tokens_in", "tokens_out", "images"):
        assert sum(s[k] for s in steps.values()) == total[k]
    # per-step costs are rounded to 6 decimals (the per-call precision), the total to 5: they agree within 1e-5
    assert sum(s["cost_usd"] for s in steps.values()) == pytest.approx(total["cost_usd"], abs=1e-5)
    later = m.since(4, by="step")  # only the calls from row 4 on, like since(start) without by
    assert "research" not in later and later["critic"]["calls"] == 2


class FakeToolModel(GenericFakeChatModel):
    """Copied from tests/test_agent.py: a streaming fake that also emits tool calls."""
    streaming: bool = False

    def bind_tools(self, tools, **kw):
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kw):
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk
        msg = next(self.messages)
        words = msg.content.split(" ") if msg.content else []
        for i, w in enumerate(words):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=w + (" " if i < len(words) - 1 else "")))
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk
        if msg.tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": 0} for c in msg.tool_calls]))


def _call(name, i):
    return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": f"c{i}", "type": "tool_call"}])


def test_create_agent_calls_tagged_with_step():
    """The loop sets the step per agent run through the invoke config; nested sub-agents set their own.
    Every expected step differs from the role's default step, so the tags come from the configs."""
    pytest.importorskip("langchain")
    from langchain.agents import create_agent
    from langchain_core.tools import tool

    meter = UsageMeter()

    def model(role, msgs):  # like make_model: the meter and mh3_role sit on the model itself
        return FakeToolModel(messages=iter(msgs), callbacks=[meter], streaming=True, metadata={"mh3_role": role})

    def researcher(cfg):
        agent = create_agent(model("researcher", [AIMessage(content="two papers read")]), [])
        return agent.invoke({"messages": [{"role": "user", "content": "read"}]}, cfg)["messages"][-1].text

    @tool
    def ask_with_step() -> str:
        """Ask the researcher; the loop passes the sub-agent's own step."""
        return researcher({"metadata": {"mh3_role": "researcher", "mh3_step": "research_phase"}})

    @tool
    def ask_without_step() -> str:
        """Ask the researcher without a config: the caller's step is inherited."""
        return researcher(None)

    main = create_agent(model("main", [_call("ask_with_step", 0), _call("ask_without_step", 1),
                                       AIMessage(content="done")]), [ask_with_step, ask_without_step])
    main.invoke({"messages": [{"role": "user", "content": "go"}]},
                {"metadata": {"mh3_role": "main", "mh3_step": "choose_model"}})
    assert [(r["role"], r["step"]) for r in meter.calls] == [
        ("main", "choose_model"), ("researcher", "research_phase"), ("main", "choose_model"),
        ("researcher", "choose_model"),  # no mh3_step in the sub-agent's config: it inherits the caller's step
        ("main", "choose_model")]
    assert list(meter.since(0, by="step")) == ["choose_model", "research_phase"]
    assert meter.since(0, by="step")["research_phase"]["calls"] == 1
