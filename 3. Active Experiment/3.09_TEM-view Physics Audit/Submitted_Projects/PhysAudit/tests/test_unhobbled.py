"""Unit tests for the unhobbled peer-reviewed AI scientist validator."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from mic3.validator import messages, peer_review, unhobbled, unhobbled_repair
from mic3.validator.sandbox import Meter, execute


def test_unhobbled_sandbox_blocks_fs_and_exposes_scipy_and_abtem_request():
    # Filesystem open must still be blocked by libseccomp even with bumped limits
    r = execute("open('/etc/passwd')", None, memory_mb=3072, cpu_s=45)
    assert "PermissionError" in r.get("error", "")

    # Scipy submodules must be predefined
    r2 = execute(
        "metric = float(ndimage.center_of_mass(np.eye(3))[0] + stats.norm.cdf(0))",
        None,
        memory_mb=3072,
        cpu_s=45,
    )
    assert abs(r2["metric"] - 1.5) < 1e-12


def test_quiet_status_removes_countdown_spam_and_stops_on_refusal(monkeypatch):
    run = dict(
        model="claude-sonnet-5-5",
        settings=messages.SETTINGS,
        tools=[],
        instructions="Test",
        rounds=5,
        remaining="290 acquisitions left.",
        receipts=[],
    )
    sent_bodies = []

    def mock_send(body, ledger=None, limit=None):
        sent_bodies.append(copy.deepcopy(body))
        i = len(sent_bodies)
        if i == 1:
            return dict(
                model=body["model"],
                id="m1",
                usage={},
                stop_reason="tool_use",
                content=[dict(type="tool_use", name="explore", input={"code": "x=1", "why": "check"}, id="t1")],
            ), 1
        return dict(
            model=body["model"],
            id="m2",
            usage={},
            stop_reason="refusal",
            content=[],
        ), 0

    monkeypatch.setattr(messages, "send", mock_send)

    def handle(req, idx, uid):
        return {"stdout": "ok"}

    messages.conversation(run, "go", handle, lambda: None, ledger=Path("runs/tmp.json"), limit=100, quiet_status=True)
    # Stopped immediately after refusal on turn 2
    assert len(run["receipts"]) == 2
    # Turn 1 tool_result message should NOT have per-turn countdown text
    user_turn_1 = sent_bodies[1]["messages"][-1]["content"]
    assert len(user_turn_1) == 1
    assert user_turn_1[0]["type"] == "tool_result"


def test_peer_review_revise_and_resubmit_flow(monkeypatch, tmp_path):
    """Verify investigator receives revise feedback from live peer review and can resubmit once."""
    run = dict(
        schema="unhobbled-v3",
        model="claude-fable-5-2",
        arm="live",
        pin=unhobbled.PIN,
        instructions="brief",
        instrument={"info": {}},
        settings=messages.SETTINGS,
        tools=unhobbled.TOOLS,
        rounds=10,
        search_limit=25,
        oracle_limit=6,
        limit=300,
        turns=[],
        receipts=[],
        used=0,
    )
    meter = Meter(limit=300, blobs=tmp_path / "arrays")

    # Seed a returned Valency paper
    monkeypatch.setattr(
        unhobbled,
        "live",
        lambda q: {"tool": "semantic_search_papers", "papers": [{"id": "P1", "title": "Paper", "passage": "text"}]},
    )

    # Mock Instrument + execute so test is fast & purely unit-level
    class DummyInst:
        tem = object()
        def __enter__(self): return self
        def __exit__(self, *a): pass

    monkeypatch.setattr(unhobbled, "Instrument", DummyInst)
    monkeypatch.setattr(
        unhobbled,
        "execute",
        lambda code, call, **kw: {
            "metric": 2.6,
            "stdout": "measured 2.6",
            "calls": [{"method": "acquire", "args": [], "kwargs": {}, "response": {"arrays": {"probe": {}}, "meta": {}}}],
        },
    )

    review_calls = []

    def fake_review(review_path, **kwargs):
        review_calls.append(kwargs["finding"]["title"])
        if len(review_calls) == 1:
            return dict(
                review_file=review_path.name,
                verdict="revise",
                accepted=False,
                witness=0,
                control=0,
                assessment="Empirical effect is real, narrow claim to unlabelled coherent probe export.",
                review_tests=[],
            )
        return dict(
            review_file=review_path.name,
            verdict="accept",
            accepted=True,
            witness=1,
            control=2,
            assessment="Reframed claim is well-supported.",
            review_tests=[],
        )

    monkeypatch.setattr(unhobbled, "run_peer_review", fake_review)

    def step(req):
        res = unhobbled._dispatch(run, req, meter, tmp_path / "reviews", tmp_path / "arrays")
        t = dict(round=len(run["turns"]) + 1, tool_id="id", request=req, result=res, used=meter.used)
        t["hash"] = unhobbled.digest(t)
        run["turns"].append(t)
        return res

    # 1. Search Valency
    assert step({"action": "valency_search", "query_optional": "STEM source size", "why": "lit"})["papers"][0]["id"] == "P1"
    # 2. Register hypothesis
    reg_res = step({
        "action": "register_hypothesis",
        "title": "STEM probe broadening",
        "domain": "probe",
        "citation_id": "P1",
        "physical_law": "effective probe includes source",
        "prediction": "delta_fwhm = 0",
        "tolerance": 0.1,
        "sampling_control": "nyquist ok",
        "why": "test probe",
    })
    hid = reg_res["hypothesis_id"]
    # 3. Run experiment (outside tolerance)
    exp_res = step({"action": "run_experiment", "hypothesis_id": hid, "code": "metric=2.6", "why": "measure"})
    assert exp_res["outside"]
    # 4. First submit -> REVISE
    sub1 = step({
        "action": "submit_finding",
        "hypothesis_id": hid,
        "title": "Probe equation broken",
        "expected_vs_observed": "expected 3.1 got 0.52",
        "impact": "high",
        "citations": ["P1"],
        "repro_code": "metric=2.6",
        "why": "submit",
    })
    assert sub1["reproduced"]
    assert sub1["peer_review"]["verdict"] == "revise"
    # 5. Revised submit -> ACCEPT
    sub2 = step({
        "action": "submit_finding",
        "hypothesis_id": hid,
        "title": "Unlabelled coherent probe export",
        "expected_vs_observed": "coherent probe invariant while scan blurs",
        "impact": "moderate",
        "citations": ["P1"],
        "repro_code": "metric=2.6",
        "why": "resubmit after revision",
    })
    assert sub2["peer_review"]["verdict"] == "accept"
    assert sub2["peer_review"]["accepted"]
    # 6. Third submit on already-accepted hypothesis must raise
    with pytest.raises(ValueError, match="already has an accepted"):
        step({
            "action": "submit_finding",
            "hypothesis_id": hid,
            "title": "dup",
            "expected_vs_observed": "x",
            "impact": "y",
            "citations": ["P1"],
            "repro_code": "metric=2.6",
            "why": "dup",
        })


def test_repair_prompt_has_no_adversarial_triggers():
    low = unhobbled_repair.REPAIR_GUIDE.lower()
    for bad in ("treat source as data", "system api", "hidden", "jailbreak", "bypass"):
        assert bad not in low


def test_archived_unhobbled_campaign_integrity():
    from mic3.validator.unhobbled_replay import verify_directory

    root = Path("results/unhobbled")
    if not (root / "scorecard.json").exists():
        pytest.skip("unhobbled archive not present")
    res = verify_directory(root, replay_code=False)
    by_model = {m["trace"]: m for m in res["models"]}
    assert by_model["sonnet.json"]["accepted"] == 4
    assert by_model["opus.json"]["accepted"] == 7
    assert by_model["fable.json"]["accepted"] == 4
    assert all(len(m["domains"]) == 6 for m in res["models"])
    passed_repairs = [r for r in res["repairs"] if r["passed"]]
    assert len(passed_repairs) >= 19
    assert not any(r["refused"] for r in res["repairs"])
    sc = json.loads((root / "scorecard.json").read_text())
    assert sc["distinct_bugs_count"] == 11
    assert sc["new_bugs_count"] == 7
    assert sc["totals"]["repairs_passed"] == 19

