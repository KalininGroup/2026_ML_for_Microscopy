"""Offline tests: no simulator, no API key, no network."""

from types import SimpleNamespace

import pytest

from autopilot import config, ledger as ledger_mod
from autopilot.__main__ import MOCK_LIMITS, demo
from autopilot.flight import Blocked, FlightController
from autopilot.instruments import Instrument, MockScope
from autopilot.router import Router
from autopilot.safety import Limit, SafetyGate
from autopilot.skills.focus import coordinate_search


class FakeClient:
    """Stands in for the OpenAI SDK client; answers as a different model than requested."""

    def __init__(self, served="some-served-model"):
        self.served = served
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            model=self.served,
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
        )


def test_roles_file_loads_and_defaults_to_auto():
    roles = config.load_roles()
    assert {"skill_writer", "physics_planner", "ui_builder"} <= set(roles)
    assert all(r.model == "auto" for r in roles.values())


def test_ledger_rejects_unknown_fields_and_bad_kind(tmp_path):
    led = ledger_mod.Ledger(tmp_path / "l.jsonl")
    with pytest.raises(KeyError):
        led.record(kind="labour", nonsense=1)
    with pytest.raises(ValueError):
        led.record(kind="thinking")


def test_router_logs_served_model_and_cost(tmp_path):
    led = ledger_mod.Ledger(tmp_path / "l.jsonl")
    client = FakeClient()
    prices = {"some-served-model": {"input": 1.0, "output": 2.0}}
    router = Router(led, client=client, prices=prices, run_id="r1")
    out = router.call("skill_writer", [{"role": "user", "content": "hi"}], board="mock", seed=3)
    assert client.calls[0]["model"] == "auto"
    assert out.served_model == "some-served-model"
    assert out.cost_usd == pytest.approx(100 / 1e6 * 1.0 + 50 / 1e6 * 2.0)
    row = ledger_mod.read(led.path)[0]
    assert row["requested_model"] == "auto" and row["served_model"] == "some-served-model"
    assert row["kind"] == "labour" and row["board"] == "mock" and row["seed"] == 3


def test_router_cost_is_none_without_prices(tmp_path):
    led = ledger_mod.Ledger(tmp_path / "l.jsonl")
    out = Router(led, client=FakeClient(), prices={}).call("reviewer", [])
    assert out.cost_usd is None
    assert ledger_mod.summarize(ledger_mod.read(led.path))["total_cost_usd"] is None


def test_router_model_override_for_bakeoffs(tmp_path):
    client = FakeClient()
    Router(ledger_mod.Ledger(tmp_path / "l.jsonl"), client=client, prices={}).call(
        "ui_builder", [], model="pinned-model"
    )
    assert client.calls[0]["model"] == "pinned-model"


def test_router_price_lookup_accepts_account_prefixed_served_id(tmp_path):
    client = FakeClient(served="accounts/fireworks/models/some-served-model")
    prices = {"some-served-model": {"input": 1.0, "output": 2.0}}
    out = Router(ledger_mod.Ledger(tmp_path / "l.jsonl"), client=client, prices=prices).call("reviewer", [])
    assert out.cost_usd == pytest.approx(100 / 1e6 * 1.0 + 50 / 1e6 * 2.0)


def test_gate_blocks_unknown_out_of_range_big_step_and_nan():
    gate = SafetyGate({"defocus_nm": Limit(-100, 100, max_step=50)})
    assert gate.check_set({"defocus_nm": 10}, {"defocus_nm": 0}).allowed
    assert not gate.check_set({"beam_current": 1}).allowed
    assert not gate.check_set({"defocus_nm": 500}).allowed
    assert not gate.check_set({"defocus_nm": 80}, {"defocus_nm": 0}).allowed
    assert not gate.check_set({"defocus_nm": float("nan")}).allowed


def test_gate_enforces_acquisition_budget(tmp_path):
    scope = MockScope(seed=0)
    gate = SafetyGate(MOCK_LIMITS, max_acquisitions=2)
    flight = FlightController(scope, gate, ledger_mod.Ledger(tmp_path / "l.jsonl"), board="mock")
    flight.acquire()
    flight.acquire()
    with pytest.raises(Blocked):
        flight.acquire()
    rows = ledger_mod.read(tmp_path / "l.jsonl")
    assert rows[-1]["gate"].startswith("blocked")
    assert gate.remaining == 0


def test_blocked_set_never_reaches_instrument(tmp_path):
    scope = MockScope(seed=0)
    flight = FlightController(
        scope, SafetyGate(MOCK_LIMITS), ledger_mod.Ledger(tmp_path / "l.jsonl"), board="mock"
    )
    with pytest.raises(Blocked):
        flight.set(defocus_nm=9999)
    assert scope.state()["defocus_nm"] == 0.0


def test_mock_scope_satisfies_interface():
    assert isinstance(MockScope(), Instrument)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_baseline_skill_improves_alignment_within_budget(tmp_path, seed):
    result = demo(seed, tmp_path / "run.jsonl")
    assert result["acquisitions"] <= 60
    assert result["score_after"] < 0.5 * result["score_before"]
    summary = ledger_mod.summarize(ledger_mod.read(tmp_path / "run.jsonl"))
    assert summary["by_kind"] == {"no-model": summary["rows"]}
    assert summary["blocked_commands"] == 0


def test_skill_stops_cleanly_when_budget_runs_out(tmp_path):
    scope = MockScope(seed=1)
    flight = FlightController(
        scope, SafetyGate(MOCK_LIMITS, max_acquisitions=7),
        ledger_mod.Ledger(tmp_path / "l.jsonl"), board="mock",
    )
    result = flight.fly(coordinate_search, spans={"defocus_nm": 80.0, "stig_x": 40.0, "stig_y": 40.0})
    assert result["acquisitions"] == 7
    assert "budget" in result["note"]
