"""Claude agent loop, offline (ScriptedLLM / ReplayLLM). Real-API tests are marked `llm`."""

import json
import os

import pytest

from microscopy import challenges, trace
from microscopy.instrument.fake import FakeInstrument
from microscopy.orchestrator.agent import TOOLS, run_agent
from microscopy.orchestrator.llm import RecordingLLM, ReplayLLM, ScriptedLLM, demo_script

CID = "um-asic-pad"


def go(turns, cid=CID, **kw):
    """The loop alone (prelude off) unless a test passes prelude=True."""
    kw.setdefault("prelude", False)
    inst = FakeInstrument.for_challenge(cid, seed=1)
    llm = ScriptedLLM(turns)
    tr = trace.MemoryTracer()
    prev = trace.set_current(tr)
    try:
        res = run_agent(inst, challenges.briefing(cid), llm=llm, **kw)
    finally:
        trace.set_current(prev)
    return res, llm, tr.events, inst


def test_demo_script_end_to_end_never_submits():
    res, _llm, events, _inst = go(demo_script(CID))
    # the fake's measure passes every gate, so the run proposes it without waiting for the script's propose_submit
    assert res.debug["agent_stop"] in ("proposed", "auto_propose") and not res.debug["fallback"]
    assert res.debug["would_submit"] and not res.debug["submitted"]
    acts = [e["action"] for e in events if e["module"] in ("agent", "human")]
    assert "tool_call" in acts and "approval_request" in acts and "approval" in acts


def test_tool_results_go_back_in_one_user_message_with_matching_ids():
    _, llm, _, _ = go([[("get_state", {}), ("acquire_view", {})], ("text", "ok")])
    msgs = llm.requests[1]["messages"]
    assistant, user = msgs[-2], msgs[-1]
    ids = [b["id"] for b in assistant["content"] if b["type"] == "tool_use"]
    assert [b["tool_use_id"] for b in user["content"]] == ids
    img = user["content"][1]["content"]
    assert any(b["type"] == "image" for b in img)


def test_claude_cannot_invent_the_number(monkeypatch):
    from microscopy import measure

    monkeypatch.setattr(measure, "measure_feature", lambda *a, **k: _fake_measurement(True))
    turns = [("measure_feature", {}), ("measure_feature", {}),
             ("propose_submit", {"value": 123.0, "confidence": 0.99, "why": "guess"})]
    res, llm, _, _ = go(turns)
    last_results = llm.requests[3]["messages"][-1]["content"]
    assert last_results[0]["is_error"] and "not within 1.5%" in last_results[0]["content"]
    assert res.debug["fallback"]  # never got a valid proposal -> fallback


def test_proposal_is_snapped_to_the_accepted_value(monkeypatch):
    """Claude's rounded copy of a number is never what gets submitted (um-asic-m3-width: 3.85e-7 for 3.816e-7)."""
    from microscopy import measure

    monkeypatch.setattr(measure, "measure_feature", lambda *a, **k: _fake_measurement(True))
    turns = [("measure_feature", {}), ("measure_feature", {}),
             ("propose_submit", {"value": 4.15e-7, "confidence": 0.5, "why": "rounded"})]
    res, *_ = go(turns)
    assert res.answer["value"] == 4.13e-7 and not res.debug["fallback"]


def test_fallback_uses_best_supported_value_without_extra_work(monkeypatch):
    from microscopy import measure

    calls = []
    monkeypatch.setattr(measure, "solve", lambda *a: calls.append(1))
    monkeypatch.setattr(measure, "measure_feature", lambda *a, **k: _fake_measurement(True))
    res, *_ = go([("measure_feature", {}), ("measure_feature", {}), ("refusal", None)])
    assert res.debug["fallback"] and "best supported value" in res.why
    assert calls == [] and res.debug["would_submit"] and res.answer["value"] == 4.13e-7


def test_tool_errors_are_returned_not_raised():
    _, llm, _, _ = go([("set_controls", {"values": {"seed": 3}}), ("text", "ok")])
    r = llm.requests[1]["messages"][-1]["content"][0]
    assert r["is_error"] and "not allowed" in r["content"]


def test_refusal_and_llm_errors_fall_back_to_scripted():
    res, *_ = go([("refusal", None)])
    assert res.debug["agent_stop"] == "refusal" and res.debug["fallback"] and res.debug["would_submit"]

    class Boom:
        def create(self, **kw):
            raise ConnectionError("api down")

    inst = FakeInstrument.for_challenge(CID, seed=1)
    res = run_agent(inst, challenges.briefing(CID), llm=Boom(), prelude=False)
    assert res.debug["agent_stop"] == "llm_error" and res.debug["would_submit"]


def test_human_rejection_zeroes_confidence():
    res, *_ = go(demo_script(CID), approve=lambda p: False)
    assert res.confidence == 0.0 and "human rejected" in res.why


def test_live_submit_needs_confirm():
    calls = []
    res, *_ = go(demo_script(CID), dry_run=False, confirm=lambda b, r: calls.append(1) or False)
    assert calls == [1] and not res.debug["submitted"]


def test_tool_schemas_are_valid():
    names = [t["name"] for t in TOOLS]
    assert len(names) == len(set(names)) and "propose_submit" in names
    for t in TOOLS:
        assert t["input_schema"]["type"] == "object" and t["description"]


def test_cassette_roundtrip(tmp_path):
    path = tmp_path / "c.json"
    inst = FakeInstrument.for_challenge(CID, seed=1)
    run_agent(inst, challenges.briefing(CID), llm=RecordingLLM(ScriptedLLM(demo_script(CID)), path), prelude=False)
    n = len(json.loads(path.read_text()))
    inst = FakeInstrument.for_challenge(CID, seed=1)
    res = run_agent(inst, challenges.briefing(CID), llm=ReplayLLM(path), prelude=False)
    assert n >= 6 and res.debug["agent_stop"] in ("proposed", "auto_propose")


@pytest.mark.llm
def test_real_claude_runs_on_fake():
    """Costs a few cents. Run: uv run pytest -m llm  (needs ANTHROPIC_API_KEY or `ant auth login`)."""
    if not os.environ.get("ANTHROPIC_API_KEY") and not os.path.exists(os.path.expanduser("~/.config/anthropic")):
        pytest.skip("no Anthropic credentials")
    inst = FakeInstrument.for_challenge(CID, seed=1)
    res = run_agent(inst, challenges.briefing(CID))
    assert res.debug["would_submit"] and res.debug["turns"] >= 1


def _fake_measurement(good: bool):
    from microscopy.measure.generic import Measurement

    return Measurement(value=4.13e-7, value_px=3.0, n_samples=12, spread=1.6, method="otsu-runs",
                       details={"good": good})


def test_good_false_measurement_is_never_submitted(monkeypatch):
    """Live um-asic-pad: a good=false streak width (4.13e-7 m) was submitted through fallback 1."""
    from microscopy import measure
    from microscopy.types import Result

    monkeypatch.setattr(measure, "measure_feature", lambda *a, **k: _fake_measurement(False))
    monkeypatch.setattr(measure, "solve", lambda *a: Result({"value": 6.0e-5}, 0.5, "solver"))
    turns = [("measure_feature", {}), ("propose_submit", {"value": None, "confidence": 0.5, "why": "x"}),
             ("refusal", None)]
    res, llm, _, _ = go(turns)
    first = llm.requests[1]["messages"][-1]["content"][0]["content"]
    assert '"accepted": false' in first
    rejected = llm.requests[2]["messages"][-1]["content"][0]
    assert rejected["is_error"] and "no accepted value" in rejected["content"]
    assert res.answer["value"] == 6.0e-5 and "scripted measure" in res.why


def test_repeated_good_measurement_is_accepted(monkeypatch):
    from microscopy import measure

    monkeypatch.setattr(measure, "measure_feature", lambda *a, **k: _fake_measurement(True))
    res, llm, _, _ = go([("measure_feature", {}), ("measure_feature", {}),
                         ("propose_submit", {"value": None, "confidence": 0.7, "why": "x"})])
    first = json.loads(llm.requests[1]["messages"][-1]["content"][0]["content"])
    second = json.loads(llm.requests[2]["messages"][-1]["content"][0]["content"])
    assert first["accepted"] is False and "one reading is not enough" in first["note"]
    assert second["accepted"] is True
    assert res.answer["value"] == 4.13e-7 and not res.debug["fallback"]


def test_budget_warning_before_turns_run_out(monkeypatch):
    from microscopy import config

    monkeypatch.setattr(config, "LLM_MAX_TURNS", 8)
    _res, llm, events, _ = go([("get_state", {})] * 8)
    assert any(e["action"] == "budget_warning" for e in events)
    texts = [b.get("text", "") for r in llm.requests for b in (r["messages"][-1]["content"]
             if isinstance(r["messages"][-1]["content"], list) else [])]
    assert any("Budget nearly spent" in t for t in texts)


def test_heavy_tool_refused_when_actions_would_run_out():
    """Live um-lens-period: a refocus (39-64 actions) ran past the 180-action budget and the run ended unsubmitted."""
    from microscopy import config
    from microscopy.measure.refocus import MAX_WRITES
    from microscopy.orchestrator import agent

    assert config.TOOL_WRITES["refocus"] >= MAX_WRITES  # the refusal must cover the measure module's worst case
    inst = FakeInstrument.for_challenge(CID, seed=1)
    tools = agent.Tools(inst, challenges.briefing(CID), None)
    inst.ledger.writes = agent.WRITE_BUDGET - 35
    with pytest.raises(ValueError, match="call propose_submit now"):
        tools.call("refocus", {})
    assert tools.call("get_state", {})  # cheap tools still work


# ---- acceptance policy, budget and srot rules (live scored runs of 2026-12-17) ------------------------------------

def _m(value: float, good: bool = True, **details):
    from microscopy.measure.generic import Measurement

    return Measurement(value=value, value_px=10.0, n_samples=4, spread=0.0, method="test",
                       details={"good": good, **details})


def _tools(cid: str = CID):
    from microscopy.orchestrator import agent

    inst = FakeInstrument.for_challenge(cid, seed=1)
    return agent.Tools(inst, challenges.briefing(cid), None), inst


def _stage(tools, value, conf):
    tools.seq += 1
    tools.stage_values.append({"value": value, "confidence": conf, "view": (1.0,), "seq": tools.seq})


def _reading(tools, value, view=(1.0,)):
    tools.seq += 1
    tools.readings.append({"value": value, "view": view, "seq": tools.seq})


def test_disagreeing_good_readings_are_not_averaged(monkeypatch):
    """Live um-lens-pillar-diameter: 471/490/467 nm all good=true, Claude submitted their mean (wrong)."""
    from microscopy import measure

    vals = iter([4.71e-7, 4.90e-7])
    monkeypatch.setattr(measure, "measure_feature", lambda *a, **k: _m(next(vals)))
    turns = [("measure_feature", {}), ("measure_feature", {}),
             ("propose_submit", {"value": 4.8e-7, "confidence": 0.6, "why": "mean"})]
    res, llm, _, _ = go(turns)
    second = json.loads(llm.requests[2]["messages"][-1]["content"][0]["content"])
    assert second["accepted"] is False and "not repeatable" in second["note"]
    refused = llm.requests[3]["messages"][-1]["content"][0]
    assert refused["is_error"] and "no accepted value" in refused["content"]
    assert res.debug["fallback"]


def test_repeat_needs_the_same_view(monkeypatch):
    """Readings at two mags (um-pic-cladding: 1.6996 at 2200x, 1.7021 at 2700x, wrong) are not a repeat."""
    from microscopy import measure

    monkeypatch.setattr(measure, "measure_feature", lambda *a, **k: _m(1.70))
    tools, inst = _tools("um-pic-cladding")
    tools.call("measure_feature", {})
    inst.set(mag=float(inst.controls()["mag"]) * 1.2)
    out = json.loads(tools.call("measure_feature", {}))
    assert out["accepted"] is False and tools.candidates() == []


def test_measure_feature_gets_the_scripted_result_as_context(monkeypatch):
    from microscopy import measure
    from microscopy.types import Result

    seen = []
    monkeypatch.setattr(measure, "measure_feature", lambda img, ro, spec, context=None: seen.append(context) or _m(5e-7))
    monkeypatch.setattr(measure, "solve", lambda *a: Result({"value": 4.9e-7}, 0.5, "solver", debug={"k": 1}))
    tools, _ = _tools()
    tools.call("measure_feature", {})
    tools.call("run_stage", {"name": "measure"})
    tools.call("measure_feature", {})
    assert seen == [None, {"value": 4.9e-7, "confidence": 0.5, "debug": {"k": 1}}]


def test_reject_reason_is_shown_and_rejections_are_capped(monkeypatch):
    """Live um-asic-pad / um-tilt-height: 8 rejected readings in a row while Claude changed detector, dwell, tilt."""
    from microscopy import measure
    from microscopy.orchestrator import agent

    monkeypatch.setattr(measure, "measure_feature", lambda *a, **k: _m(4e-7, False, reject_reason="implausible"))
    tools, _ = _tools()
    outs = [json.loads(tools.call("measure_feature", {})) for _ in range(agent.MAX_REJECTED_IN_A_ROW)]
    assert all(o["reject_reason"] == "implausible" and o["accepted"] is False for o in outs)
    assert "measure_feature is off now" in outs[-1]["note"]
    with pytest.raises(ValueError, match="rejected readings in a row"):
        tools.call("measure_feature", {})


def test_scripted_measure_is_capped(monkeypatch):
    from microscopy import measure
    from microscopy.orchestrator import agent
    from microscopy.types import Result

    monkeypatch.setattr(measure, "solve", lambda *a: Result({}, 0.0, "no sidewall band"))
    tools, _ = _tools()
    for _ in range(agent.MAX_MEASURE_STAGES):
        tools.call("run_stage", {"name": "measure"})
    with pytest.raises(ValueError, match="already ran"):
        tools.call("run_stage", {"name": "measure"})


def test_all_gates_passed_means_propose_now(monkeypatch):
    """Live um-lens-diameter: confidence 1.0, proposed at once, solved. 0.83 (um-asic-m3-width) was wrong."""
    from microscopy import measure
    from microscopy.types import Result

    conf = iter([1.0, 0.83])
    monkeypatch.setattr(measure, "solve", lambda *a: Result({"value": 4.27e-4}, next(conf), "circle fit"))
    tools, _ = _tools()
    assert "propose_submit(value=null) now" in json.loads(tools.call("run_stage", {"name": "measure"}))["advice"]
    tools2, _ = _tools()
    tools2.measure_stages, tools2.stage_values = 0, []
    assert "advice" not in json.loads(tools2.call("run_stage", {"name": "measure"}))


def test_fallback_order_agreement_then_full_gates_then_repeats_then_confidence():
    tools, _ = _tools("um-mems-gap")  # tolerance 3 %
    # um-mems-gap: scripted 16 nm and 6 nm (conf 0.5) were absurd; two readings at one view (1.5421/1.5416 um) right
    _stage(tools, 1.585e-8, 0.5)
    _stage(tools, 6.4e-9, 0.5)
    _reading(tools, 1.5421e-6)
    _reading(tools, 1.5416e-6)
    assert tools.candidates()[0]["tier"] == 3 and abs(tools.candidates()[0]["value"] - 1.54185e-6) < 1e-12
    _stage(tools, 9.0e-7, 1.0)  # all gates passed beats a repeat
    assert tools.candidates()[0]["value"] == 9.0e-7
    _stage(tools, 1.55e-6, 0.4)  # agrees with the repeated readings: independent agreement beats everything
    assert tools.candidates()[0]["tier"] == 1 and tools.candidates()[0]["value"] == 1.55e-6

    lone, _ = _tools("um-lens-period")
    _stage(lone, 3.094e-7, 0.83)  # um-lens-period: scripted 309.4 nm and a reading of 311.4 nm agreed
    _stage(lone, 1.211e-6, 0.17)
    assert [c["tier"] for c in lone.candidates()] == [4, 4] and lone.candidates()[0]["value"] == 3.094e-7
    _reading(lone, 3.114e-7)
    assert lone.candidates()[0]["tier"] == 1 and lone.candidates()[0]["value"] == 3.094e-7
    assert "Two independent readings agree" in lone._advice()


def test_fallback_runs_scripted_measure_before_a_lone_reading(monkeypatch):
    from microscopy import measure
    from microscopy.types import Result

    monkeypatch.setattr(measure, "measure_feature", lambda *a, **k: _fake_measurement(True))
    monkeypatch.setattr(measure, "solve", lambda *a: Result({"value": 6.0e-5}, 0.5, "solver"))
    res, *_ = go([("measure_feature", {}), ("refusal", None)])
    assert res.answer["value"] == 6.0e-5 and "scripted measure" in res.why

    monkeypatch.setattr(measure, "solve", lambda *a: Result({}, 0.0, "no square pad"))
    res, *_ = go([("measure_feature", {}), ("refusal", None)])
    assert res.answer["value"] == 4.13e-7 and "not repeated" in res.why


def test_srot_left_by_the_measure_stage_is_explained_not_fixed(monkeypatch):
    """Live: Claude zeroed the scripted measure's srot (~85 deg) in um-mems-width, -gap, -pitch, m3, grating-pitch."""
    from microscopy import measure
    from microscopy.types import Result

    def solve(inst, briefing):
        inst.set(srot=1.48)
        return Result({"value": 4.0e-7}, 0.5, "upright lines")

    monkeypatch.setattr(measure, "solve", solve)
    tools, inst = _tools()
    inst.set(rot=0.0, tilt=0.0)  # the fake starts with stage rotation; find_candidates needs it at 0 too
    out = json.loads(tools.call("run_stage", {"name": "measure"}))
    assert out["view"]["srot_deg"] == pytest.approx(84.8, abs=0.1) and "on purpose" in out["srot_note"]
    assert "on purpose" in json.loads(tools.call("get_state", {}))["srot_note"]
    assert "not stage x, y" in json.loads(tools.call("move_to", {"x": 0.0, "y": 0.0}))["note"]
    cands = json.loads(tools.call("find_candidates", {"k": 2}))
    assert "set to 0" in cands["note"] and float(inst.controls()["srot"]) == 0.0
    assert "not re-checks" in json.loads(tools.call("set_controls", {"values": {"srot": 0.5}}))["note"]


def test_heavy_tool_refused_near_the_deadline():
    """The loop checks the clock only before asking Claude; one refocus took 374 s (um-pic-cladding)."""
    from microscopy import config

    tools, inst = _tools()
    inst.ledger.run = {"time_used": config.SUBMIT_DEADLINE_S - 100}
    with pytest.raises(ValueError, match="s are left: call propose_submit now"):
        tools.call("refocus", {})
    with pytest.raises(ValueError, match="s are left"):
        tools.call("run_stage", {"name": "measure"})
    assert tools.refusal("autofocus") is None


def test_ask_human_hidden_without_an_operator():
    """Live um-asic-pad and um-tilt-height wasted a turn each on 'No operator is available'."""
    _, llm, _, _ = go([("text", "ok")])
    assert "ask_human" not in [t["name"] for t in llm.requests[0]["tools"]]
    _, llm, _, _ = go([("text", "ok")], ask=lambda q: "yes")
    assert "ask_human" in [t["name"] for t in llm.requests[0]["tools"]]


# ---- prelude and auto-propose (time per run, live scored runs of 2026-12-17) ---------------------------------------

def _stub_stages(monkeypatch, measure_results):
    """align / locate / measure that cost nothing; measure.solve returns the given Results in order."""
    from microscopy import align, locate, measure
    from microscopy.types import Result

    calls = []
    monkeypatch.setattr(align, "solve", lambda *a: calls.append("align") or Result({}, 0.0, "aligned"))
    monkeypatch.setattr(locate, "solve", lambda *a: calls.append("locate") or Result({"x": 0.0, "y": 0.0}, 0.0, "found"))
    it = iter(measure_results)
    monkeypatch.setattr(measure, "solve", lambda *a: calls.append("measure") or next(it))
    return calls


def test_prelude_runs_the_stages_before_the_first_llm_call(monkeypatch):
    """Every live run spent its first 4 turns asking for align, locate, measure, get_state."""
    from microscopy.types import Result

    calls = _stub_stages(monkeypatch, [Result({"value": 4.0e-7}, 0.5, "box fit; gates failed: G3")])
    res, llm, events, _ = go([("propose_submit", {"value": None, "confidence": 0.5, "why": "x"})], prelude=True)
    assert calls == ["align", "locate", "measure"]
    first = llm.requests[0]["messages"][0]["content"]
    assert "Already done" in first and "run_stage('measure') -> " in first and "get_state -> " in first
    assert len(llm.requests) == 1 and res.answer["value"] == 4.0e-7 and res.debug["agent_stop"] == "proposed"
    pre = [e for e in events if e["action"] == "tool_call" and e["params"].get("prelude")]
    assert [e["params"]["tool"] for e in pre] == ["run_stage", "run_stage", "run_stage", "get_state"]
    llm_calls = [e for e in events if e["action"] == "llm_call"]
    assert "t_run_s" in llm_calls[0]["params"] and "writes" in llm_calls[0]["params"]


def test_prelude_measure_counts_towards_the_cap(monkeypatch):
    from microscopy.orchestrator import agent
    from microscopy.types import Result

    _stub_stages(monkeypatch, [Result({}, 0.0, "no band")] * (agent.MAX_MEASURE_STAGES + 1))
    turns = [("run_stage", {"name": "measure"})] * agent.MAX_MEASURE_STAGES  # the prelude already ran one
    _res, llm, _, _ = go(turns, prelude=True)
    last = llm.requests[agent.MAX_MEASURE_STAGES]["messages"][-1]["content"][0]
    assert last["is_error"] and "already ran" in last["content"]


def test_all_gates_passed_in_the_prelude_needs_no_llm_call(monkeypatch):
    """Live um-lens-diameter: confidence 1.0 at 94 s, then 2 more turns and a get_state before the submit at 98 s."""
    from microscopy.types import Result

    _stub_stages(monkeypatch, [Result({"value": 4.269e-4}, 1.0, "circle fit; gates failed: none")])
    seen = []
    res, llm, events, _ = go([("get_state", {})], cid="um-lens-diameter", prelude=True,
                             approve=lambda p: seen.append(p) or True)
    assert llm.requests == [] and res.debug["turns"] == 0
    assert res.debug["agent_stop"] == "auto_propose" and res.answer["value"] == 4.269e-4 and res.confidence == 1.0
    assert seen and seen[0]["value"] == 4.269e-4  # the human gate on the proposal still runs
    assert any(e["action"] == "auto_propose" for e in events)


def test_auto_propose_still_needs_the_live_confirm(monkeypatch):
    from microscopy.types import Result

    _stub_stages(monkeypatch, [Result({"value": 4.269e-4}, 1.0, "circle fit")])
    calls = []
    res, *_ = go([], cid="um-lens-diameter", prelude=True, dry_run=False, confirm=lambda b, r: calls.append(1) or False)
    assert calls == [1] and not res.debug["submitted"]


def test_agreement_ends_the_run_without_another_turn(monkeypatch):
    """Live um-mems-pitch: scripted 14.467 then 14.447 um agreed at 264 s; 3 more turns, submitted at 272 s."""
    from microscopy.types import Result

    _stub_stages(monkeypatch, [Result({"value": 1.4467e-5}, 0.5, "comb fit; gates failed: G3"),
                               Result({"value": 1.4447e-5}, 0.5, "comb fit; gates failed: G3")])
    turns = [("run_stage", {"name": "measure"}), ("acquire_view", {}),
             ("propose_submit", {"value": None, "confidence": 0.9, "why": "x"})]
    res, llm, _, _ = go(turns, cid="um-mems-pitch", prelude=True)
    assert len(llm.requests) == 1 and res.debug["agent_stop"] == "auto_propose"
    assert res.answer["value"] == 1.4447e-5 and res.confidence == 0.5  # the latest of the two; its own gate share


def test_one_good_reading_or_a_repeat_alone_is_left_to_claude(monkeypatch):
    """Tier 3 (two good readings at one view, no scripted value) is not proposed by rule: um-lens-pillar-diameter's
    471/467 nm would have passed it and were wrong."""
    from microscopy import measure

    monkeypatch.setattr(measure, "measure_feature", lambda *a, **k: _fake_measurement(True))
    res, llm, _, _ = go([("measure_feature", {}), ("measure_feature", {}),
                         ("propose_submit", {"value": None, "confidence": 0.7, "why": "x"})])
    assert len(llm.requests) == 3 and res.debug["agent_stop"] == "proposed"


def test_prelude_stage_error_goes_to_claude(monkeypatch):
    from microscopy import measure
    from microscopy.types import Result

    _stub_stages(monkeypatch, [Result({}, 0.0, "unused")])

    def boom(*a):
        raise RuntimeError("solver crashed")

    monkeypatch.setattr(measure, "solve", boom)
    res, llm, _, _ = go([("text", "nothing to propose")], prelude=True)
    assert "Error: RuntimeError: solver crashed" in llm.requests[0]["messages"][0]["content"]
    assert res.debug["fallback"] and res.debug["would_submit"]


def test_refocus_runs_once_per_run(monkeypatch):
    """Live: no second refocus helped; um-pic-grating-pitch and um-lens-period ran out of actions in theirs."""
    from microscopy import measure

    calls = []
    monkeypatch.setattr(measure, "refocus", lambda inst: calls.append(1))
    tools, _ = _tools()
    tools.call("refocus", {})
    with pytest.raises(ValueError, match="refocus already ran"):
        tools.call("refocus", {})
    assert calls == [1]
