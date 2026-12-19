"""LithoGuard v2 test-suite (plain asserts; run: python test_v2.py). No API calls are made:
the live agent loops are exercised against a fake client."""
import importlib.util, json, sys, types
from dataclasses import replace
from pathlib import Path
import numpy as np
from twinlitho import Process, TwinLitho, geometry, metrics
from calibration import calibrate, coupon
import calibration_v2 as C
import lithoguard as L
import scenarios_v2 as S
from autonomy import run_policy

ROOT = Path(__file__).parent
PASSED = []


def test(fn):
    fn(); PASSED.append(fn.__name__); print("PASS", fn.__name__, flush=True)
    return fn


@test
def planner_matches_preserved_v1():
    """Refactored planner must give bit-identical doses to the backed-up v1 module."""
    backup = ROOT.parent / "LithoGuard_v1_original_backup" / "lithoguard.py"
    if not backup.exists():
        print("  (backup not found, skipped)"); return
    spec = importlib.util.spec_from_file_location("lithoguard_v1", backup)
    v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
    t = TwinLitho(Process(dx=2, dy=-1)); m = geometry("rings", 101)
    for robust in (False, True):
        assert np.array_equal(L.optimize(m, t, robust, steps=15), v1.optimize(m, t, robust, steps=15))


@test
def gradient_finite_difference():
    t = C.SubpixelTwin(Process(dx=1, dy=-1), .3, -.2)
    m = geometry("dots", 7)
    obj = L.objective(m, [(t, .6), (TwinLitho(Process()), .4)])
    rng = np.random.default_rng(3)
    d = rng.uniform(0, 3, m.size)
    _, g = obj(d)
    for i in rng.choice(m.size, 6, replace=False):
        e = np.zeros_like(d); e[i] = 1e-6
        fd = (obj(d + e)[0] - obj(d - e)[0]) / 2e-6
        assert abs(fd - g[i]) <= 1e-6 * max(1, abs(fd)) + 1e-9, (fd, g[i])


@test
def subpixel_twin_adjoint_and_integer_limit():
    rng = np.random.default_rng(0); a, b = rng.normal(size=(2, 80, 80))
    t = C.SubpixelTwin(Process(dx=2, dy=-1), -.35, .45)
    assert np.isclose(np.vdot(t.forward(a), b), np.vdot(a, t.adjoint(b)))
    p = Process(dx=2, dy=-1)
    assert np.allclose(C.SubpixelTwin(p, 0, 0).forward(a), TwinLitho(p).forward(a))


@test
def v2_recovers_halo_fraction_where_v1_cannot():
    p = S.PRIOR; true = replace(p, dx=1, dy=1, gain=.92, core=1.25, fraction=.26)
    d = coupon(); obs = TwinLitho(true).forward(d) + np.random.default_rng(5).normal(0, .08, d.shape)
    e1, _ = calibrate(d, obs, p)
    e2, _ = C.calibrate_v2(d, obs, p)
    assert abs(e2.fraction - .26) < .02 and abs(e2.gain - .92) < .02
    assert abs(e2.gain - .92) < abs(e1.gain - .92)


@test
def subpixel_drift_and_modelfree_noise():
    tr = S.Truth(replace(S.PRIOR, dx=3, dy=-2, gain=.95, core=1.2), .06, .37, -.21)
    d = C.coupon_fiducial(); obs = tr.observe(d, np.random.default_rng(9))
    est, info = C.calibrate_subpixel(d, obs, S.PRIOR)
    p, fx, fy = est
    assert abs(p.dx + fx - 3.37) < .06 and abs(p.dy + fy + 2.21) < .06, (p.dx + fx, p.dy + fy)
    assert abs(info["noise_sigma_modelfree"] - .06) / .06 < .15


@test
def posterior_reasonable_and_risk_bounded():
    tr = S.Truth(replace(S.PRIOR, dx=0, dy=-3, gain=1.05, core=1.0), .05)
    d = C.coupon_fiducial(); obs = tr.observe(d, np.random.default_rng(2))
    samples, summ = C.posterior_subpixel(d, obs, S.PRIOR, n=6, seed=0)
    assert len(samples) == 6 and all(summ[k]["std"] >= 0 for k in ("gain", "core", "fraction"))
    assert summ["gain"]["p05"] - .05 < 1.05 < summ["gain"]["p95"] + .05
    m = geometry("lines", 5); dose = L.optimize(m, C.make_twin(samples[0]), False, steps=10)
    r = C.risk_map_twins(dose, [C.make_twin(s) for s in samples])
    assert r.shape == m.shape and r.min() >= 0 and r.max() <= 1


@test
def policy_uses_only_acquire_and_respects_budget():
    dt = S.drifting_truths(1, seed=123)[0]
    calls = []
    rng = np.random.default_rng(0)

    def acquire(t, dose):
        calls.append(t); return dt.at(t).observe(dose, rng)
    m = geometry("dots", 401)
    dose, log, _ = run_policy(m, acquire, S.PRIOR, n_boot=3, seed=0)
    assert calls == [0, 1] and log["n_diagnostics"] == 2
    assert np.isfinite(dose).all() and dose.min() >= 0 and dose.max() <= S.PRIOR.cap + 1e-8
    assert log["choice"] in ("nominal", "robust")


@test
def drift_test_distinguishes_static_and_drifting():
    static = S.Truth(replace(S.PRIOR, dx=1, dy=0), .05)
    moving = S.DriftingTruth(static, 1.0, 0.0, 0.0, ())
    m = geometry("lines", 402)
    for truth, expect in ((static, False), (moving, True)):
        rng = np.random.default_rng(4)
        at = (lambda t: truth.at(t)) if isinstance(truth, S.DriftingTruth) else (lambda t: truth)
        _, log, _ = run_policy(m, lambda t, d: at(t).observe(d, rng), S.PRIOR, n_boot=3)
        assert log["drift_test"]["drifting"] is expect, log["drift_test"]


@test
def agent_v2_budgets_and_errors():
    import claude_agent_v2 as A
    e = A.ExperimentV2(seed=3)
    assert "error" in e.execute("plan", {"mode": "calibrated", "margin": .1, "robust": False})
    assert "error" in e.execute("forecast", {})
    assert "error" in e.execute("trial", {"plan_id": "P9"})
    assert "error" in e.execute("diagnose", {"coupon": "nope"})
    for _ in range(3):
        assert "error" not in e.execute("diagnose", {"coupon": "fiducial"})
    assert "error" in e.execute("diagnose", {"coupon": "fiducial"})
    r = e.execute("plan", {"mode": "extrapolated", "margin": .5, "robust": False})
    assert "error" in r


@test
def agent_v2_offline_deterministic():
    import claude_agent_v2 as A
    out = []
    for _ in range(2):
        e = A.ExperimentV2(seed=5); A.offline(e); out.append(json.dumps(e.log, default=float))
    assert out[0] == out[1]


# ---------------------------------------------------------------- fake Anthropic client
class _Block(types.SimpleNamespace):
    def model_dump(self, exclude_none=True):
        return {k: v for k, v in vars(self).items() if v is not None}


def _resp(blocks, stop, out_tokens=50):
    return types.SimpleNamespace(content=blocks, stop_reason=stop, model="fake",
                                 usage=types.SimpleNamespace(input_tokens=100, output_tokens=out_tokens))


class _FakeMessages:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def create(self, **kw):
        self.calls.append(json.loads(json.dumps(kw, default=str)))
        return self.script.pop(0)


def _fake_client(script):
    msgs = _FakeMessages(script)
    return types.SimpleNamespace(messages=msgs, beta=types.SimpleNamespace(messages=msgs)), msgs


@test
def agent_v2_live_loop_with_fake_client():
    import claude_agent_v2 as A
    sys.modules.setdefault("anthropic", types.ModuleType("anthropic"))
    script = [
        _resp([_Block(type="thinking", thinking="", signature="sig"),
               _Block(type="tool_use", id="t1", name="diagnose", input={"coupon": "fiducial"}),
               _Block(type="tool_use", id="t2", name="trial", input={"plan_id": "nope"})], "tool_use"),
        _resp([_Block(type="text", text="Report.")], "end_turn"),
    ]
    client, msgs = _fake_client(script)
    e = A.ExperimentV2(seed=2)
    out = A.live(e, "claude-opus-5-5", client=client)
    first, second = msgs.calls
    assert first["betas"] == ["server-side-fallback-2026-07-01"] and first["fallbacks"] == "default"
    assert first["output_config"] == {"effort": "medium"} and first["max_tokens"] >= 4096
    assert "tool_choice" not in first
    sent = second["messages"]
    assert sent[1]["content"][0]["type"] == "thinking"          # thinking block passed back unchanged
    results = sent[2]["content"]
    assert results[0].get("is_error") is None and results[1]["is_error"] is True
    assert out["total_input_tokens"] == 200 and out["assistant_text"] == ["Report."]


@test
def agent_v2_stops_on_max_tokens():
    import claude_agent_v2 as A
    client, msgs = _fake_client([_resp([_Block(type="text", text="partial")], "max_tokens", 8000)])
    out = A.live(A.ExperimentV2(seed=2), "claude-opus-5-5", client=client)
    assert len(msgs.calls) == 1 and "stop_reason=max_tokens" in out["assistant_text"][-1]


@test
def agent_v1_bugfix_regression():
    """v1 agent: max_tokens raised from 600, stop_reason recorded, tool errors flagged."""
    import claude_agent as V1
    script = [_resp([_Block(type="tool_use", id="a", name="trial", input={"mode": "calibrated", "margin": .1})], "tool_use"),
              _resp([_Block(type="text", text="done")], "end_turn")]
    client, msgs = _fake_client(script)
    fake = types.ModuleType("anthropic"); fake.Anthropic = lambda **kw: client
    real = sys.modules.get("anthropic"); sys.modules["anthropic"] = fake
    import os
    old = os.environ.get("ANTHROPIC_API_KEY"); os.environ["ANTHROPIC_API_KEY"] = "test-not-a-key"
    try:
        out = V1.live(V1.Experiment(), "fake-model")
    finally:
        if real is not None: sys.modules["anthropic"] = real
        if old is None: os.environ.pop("ANTHROPIC_API_KEY")
        else: os.environ["ANTHROPIC_API_KEY"] = old
    assert msgs.calls[0]["max_tokens"] >= 4096
    assert out["usage"][0]["stop_reason"] == "tool_use"
    assert msgs.calls[1]["messages"][2]["content"][0]["is_error"] is True   # "Diagnose first"


if __name__ == "__main__":
    print(f"PASS - {len(PASSED)} v2 tests")
