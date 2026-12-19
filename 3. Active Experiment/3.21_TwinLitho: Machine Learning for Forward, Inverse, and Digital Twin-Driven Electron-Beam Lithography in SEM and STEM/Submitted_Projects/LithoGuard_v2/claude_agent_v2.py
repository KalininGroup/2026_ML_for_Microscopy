"""LithoGuard v2: Claude-directed *virtual* experiment with uncertainty-aware tools.

Simulation only - never connects to hardware. The v1 agent (claude_agent.py)
is kept unchanged apart from bug fixes.

What the agent can do (each diagnose/trial advances the simulated clock by one
step; in the 'drifting' scenario the beam drift keeps moving):
  diagnose(coupon)     - expose a diagnostic coupon, fit the sub-pixel twin,
                         return estimates with bootstrap uncertainty and a
                         model-misfit ratio
  forecast()           - drift-change test and linear drift forecast for the
                         next write, with propagated uncertainty
  plan(mode, margin)   - plan a dose for the next write; returns the *predicted*
                         IoU distribution under the calibration ensemble
                         (no ground truth, no budget cost, limited count)
  trial(plan_id)       - write a planned dose; returns the measured virtual IoU
  status()

Modes:
  offline  (default) deterministic scripted policy, no API calls, NOT a Claude result
  --live   Claude chooses the tool calls (billable; hard caps on calls and tokens)

Usage:
  python claude_agent_v2.py --scenario drifting --seed 11 --output agent_v2_offline.json
  python claude_agent_v2.py --live --scenario drifting --seed 11 --output agent_v2_live.json
Credentials for --live: `ant auth login` or ANTHROPIC_API_KEY; otherwise the script
asks for a key without echoing or saving it.
"""
from dataclasses import replace, asdict
from pathlib import Path
import argparse, os, getpass, json
import numpy as np
from twinlitho import geometry, metrics
from calibration_v2 import (COUPONS, calibrate_subpixel, posterior_subpixel, make_twin, design_score,
                            expected_iou_twins)
from autonomy import drift_of, with_drift, drift_std, drift_ensemble, DRIFT_FLOOR, JITTER_PRIOR, Z_THRESHOLD
from lithoguard import optimize
import scenarios_v2 as S

DEFAULT_MODEL = "claude-opus-5-5"
# Published list prices (USD per million tokens) used only for a printed cost estimate.
PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
MAX_CALLS = 12
TOKEN_BUDGET = 120_000          # hard stop on cumulative input+output tokens in live mode
DIAG_BUDGET, TRIAL_BUDGET, PLAN_BUDGET = 3, 3, 6


class ExperimentV2:
    def __init__(self, seed=11, family="dots", scenario="drifting"):
        self.prior = S.PRIOR
        rng = np.random.default_rng(seed)
        if scenario == "drifting":
            self.truth = S.drifting_truths(1, seed=seed, steps=12)[0]
        else:
            self.truth = S.family_truths("In-model random", 1 + seed % 5)[-1]
        self.scenario = scenario
        self.noise_rng = np.random.default_rng([seed, 1])
        self.target = geometry(family, 400 + seed)
        self.t = 0
        self.diags, self.plans, self.trials, self.log = [], {}, [], []

    def _truth_at(self, t):
        return self.truth.at(t) if self.scenario == "drifting" else self.truth

    # ----------------------------------------------------------------- tools
    def diagnose(self, coupon="fiducial"):
        if len(self.diags) >= DIAG_BUDGET:
            return {"error": "Diagnostic budget exhausted"}
        if coupon not in COUPONS:
            return {"error": f"Unknown coupon; choose one of {sorted(COUPONS)}"}
        d = COUPONS[coupon]()
        obs = self._truth_at(self.t).observe(d, self.noise_rng)
        est, info = calibrate_subpixel(d, obs, self.prior)
        samples, summ = posterior_subpixel(d, obs, self.prior, n=6, seed=len(self.diags), estimate=est, info=info)
        self.diags.append(dict(t=self.t, coupon=coupon, dose=d, obs=obs, est=est, samples=samples))
        suggestion = {k: round(design_score(f(), est[0], [x["dose"] for x in self.diags], info["noise_sigma"]), 2)
                      for k, f in COUPONS.items()}
        out = {"time_step": self.t, "coupon": coupon,
               "estimate": {k: round(v["estimate"], 4) for k, v in summ.items()},
               "std": {k: round(v["std"], 4) for k, v in summ.items()},
               "noise_sigma_fit": round(info["noise_sigma"], 4),
               "noise_sigma_modelfree": round(info["noise_sigma_modelfree"], 4),
               "misfit_ratio": round(info["misfit_ratio"], 3),
               "next_coupon_information_score": suggestion,
               "note": "Bootstrap std assumes the model family is correct; misfit_ratio > ~1.1 suggests it is not."}
        self.t += 1
        return out

    def _predictive(self, mode):
        """Return (center, sigma, samples) for the next write time."""
        if not self.diags:
            raise ValueError("Diagnose first")
        last = self.diags[-1]
        sd_last = np.hypot(drift_std(last["samples"]), DRIFT_FLOOR)
        if mode == "extrapolated":
            if len(self.diags) < 2:
                raise ValueError("Extrapolation needs two diagnostics")
            prev = self.diags[-2]
            sd_prev = np.hypot(drift_std(prev["samples"]), DRIFT_FLOOR)
            dt = last["t"] - prev["t"]
            vel = (drift_of(last["est"]) - drift_of(prev["est"])) / dt
            k = self.t - last["t"]
            pred = drift_of(last["est"]) + k * vel
            kk = k / dt
            sigma = np.sqrt((1 + kk) ** 2 * sd_last ** 2 + kk ** 2 * sd_prev ** 2 + k * JITTER_PRIOR ** 2)
            return with_drift(last["est"], *pred), sigma, [with_drift(s, *pred) for s in last["samples"]]
        # 'calibrated': latest estimate, assumed static, with random-walk allowance
        k = self.t - last["t"]
        sigma = np.sqrt(sd_last ** 2 + k * JITTER_PRIOR ** 2)
        return last["est"], sigma, last["samples"]

    def forecast(self):
        if len(self.diags) < 2:
            return {"error": "Forecast needs at least two diagnostics"}
        a, b = self.diags[-2], self.diags[-1]
        sa = np.hypot(drift_std(a["samples"]), DRIFT_FLOOR)
        sb = np.hypot(drift_std(b["samples"]), DRIFT_FLOOR)
        delta = drift_of(b["est"]) - drift_of(a["est"])
        z = np.abs(delta) / np.sqrt(sa ** 2 + sb ** 2)
        center, sigma, _ = self._predictive("extrapolated")
        return {"drift_change_px": np.round(delta, 3).tolist(), "z_scores": np.round(z, 2).tolist(),
                "significant_drift": bool(np.any(z > Z_THRESHOLD)),
                "velocity_px_per_step": np.round(delta / (b["t"] - a["t"]), 3).tolist(),
                "next_write_time_step": self.t,
                "predicted_drift_px": np.round(drift_of(center), 3).tolist(),
                "predicted_drift_sigma_px": np.round(sigma, 3).tolist(),
                "assumption": "constant velocity plus random-walk jitter (prior 0.2 px/step)"}

    def plan(self, mode="calibrated", margin=0.10, robust=False):
        if len(self.plans) >= PLAN_BUDGET:
            return {"error": "Planning budget exhausted"}
        if mode not in ("calibrated", "extrapolated"):
            return {"error": "mode must be calibrated or extrapolated"}
        margin = float(margin)
        if not 0.05 <= margin <= 0.20:
            return {"error": "Margin outside allowed range 0.05-0.20"}
        try:
            center, sigma, samples = self._predictive(mode)
        except ValueError as exc:
            return {"error": str(exc)}
        members = drift_ensemble(center, sigma, samples)
        if robust:
            models = [(make_twin(center), .4)] + [(make_twin(m), .6 / len(members)) for m in members]
            dose = optimize(self.target, make_twin(center), margin=margin, models=models)
        else:
            dose = optimize(self.target, make_twin(center), robust=False, margin=margin)
        rng = np.random.default_rng(len(self.plans) + 1000)
        twins = [make_twin(m) for m in drift_ensemble(center, sigma, samples, rng=rng, n=12)]
        mean, worst = expected_iou_twins(dose, self.target, twins)
        pid = f"P{len(self.plans) + 1}"
        self.plans[pid] = dict(dose=dose, for_time=self.t, mode=mode, robust=bool(robust), margin=margin)
        return {"plan_id": pid, "mode": mode, "robust": bool(robust), "margin": margin,
                "planned_for_time_step": self.t, "predicted_IoU_mean": round(mean, 4),
                "predicted_IoU_worst_of_12": round(worst, 4), "mean_normalized_dose": round(float(dose.mean()), 4),
                "note": "Prediction from the calibrated ensemble only; not a measurement."}

    def trial(self, plan_id):
        if len(self.trials) >= TRIAL_BUDGET:
            return {"error": "Trial budget exhausted"}
        if plan_id not in self.plans:
            return {"error": "Unknown plan_id"}
        p = self.plans[plan_id]
        stale = p["for_time"] != self.t
        dose = p["dose"]
        assert np.isfinite(dose).all() and dose.min() >= 0 and dose.max() <= self.prior.cap + 1e-8
        iou = float(metrics(self._truth_at(self.t).forward(dose) >= 1, self.target, self.prior.pitch)["IoU"])
        r = {"trial": len(self.trials) + 1, "plan_id": plan_id, "time_step": self.t, "measured_IoU": round(iou, 4),
             "plan_was_for_time_step": p["for_time"], "stale_plan": stale,
             "mean_normalized_dose": round(float(dose.mean()), 4)}
        self.trials.append(r)
        self.t += 1
        return r

    def status(self):
        best = max(self.trials, key=lambda r: r["measured_IoU"]) if self.trials else None
        return {"time_step": self.t, "diagnostics_remaining": DIAG_BUDGET - len(self.diags),
                "trials_remaining": TRIAL_BUDGET - len(self.trials),
                "plans_remaining": PLAN_BUDGET - len(self.plans), "best_trial": best,
                "scenario": self.scenario, "simulation_only": True}

    def execute(self, name, args):
        args = args or {}
        try:
            if name == "diagnose":
                result = self.diagnose(args.get("coupon", "fiducial"))
            elif name == "forecast":
                result = self.forecast()
            elif name == "plan":
                result = self.plan(args.get("mode", "calibrated"), args.get("margin", 0.10), bool(args.get("robust", False)))
            elif name == "trial":
                result = self.trial(args.get("plan_id"))
            elif name == "status":
                result = self.status()
            else:
                result = {"error": "Unknown tool"}
        except (ValueError, TypeError) as exc:
            result = {"error": str(exc)}
        self.log.append({"tool": name, "input": args, "result": result})
        return result


TOOLS = [
    {"name": "diagnose",
     "description": "Expose a diagnostic coupon in the simulated twin (advances the clock one step) and fit drift "
                    "(sub-pixel), gain, core width and halo fraction. Returns estimates, bootstrap std, noise "
                    "estimates, misfit ratio, and an information score for each coupon as the next diagnostic.",
     "input_schema": {"type": "object", "properties": {"coupon": {"type": "string", "enum": ["fiducial", "proximity"]}},
                      "required": ["coupon"], "additionalProperties": False}},
    {"name": "forecast",
     "description": "Compare the last two diagnostics: drift change, z-scores, significance, velocity, and the "
                    "predicted drift (with sigma) at the next write. Free; does not advance the clock.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "plan",
     "description": "Plan a dose for the next write (free, does not advance the clock, at most 6). mode=calibrated "
                    "uses the latest diagnostic as static; mode=extrapolated uses the linear drift forecast. "
                    "robust=true optimizes over the uncertainty ensemble. Returns predicted IoU (mean and worst "
                    "of 12 ensemble members) - a prediction, not a measurement.",
     "input_schema": {"type": "object", "properties": {
         "mode": {"type": "string", "enum": ["calibrated", "extrapolated"]},
         "margin": {"type": "number", "minimum": 0.05, "maximum": 0.2},
         "robust": {"type": "boolean"}}, "required": ["mode", "margin", "robust"], "additionalProperties": False}},
    {"name": "trial",
     "description": "Write a planned dose in the simulated twin at the current time step and measure IoU "
                    "(advances the clock one step; at most 3). A plan made for an earlier time step is stale.",
     "input_schema": {"type": "object", "properties": {"plan_id": {"type": "string"}}, "required": ["plan_id"],
                      "additionalProperties": False}},
    {"name": "status", "description": "Clock, remaining budgets and best measured trial.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
]

SYSTEM = ("You are a research experiment planner for a synthetic electron-beam lithography digital twin. "
          "Use only the supplied tools; every number you report must come from a tool result. All results are "
          "simulation, never physical fabrication. Respect the budgets. Time matters: diagnostics and trials each "
          "advance the clock and the beam may drift between steps. Finish with a short report: best measured IoU, "
          "dose, which decisions helped, and limitations.")
TASK = ("Goal: maximize the measured IoU of the target pattern in as few trials as possible. Budgets: 3 diagnostics, "
        "3 trials, 6 plans. Decide which coupons to expose, whether the beam is drifting, which planning mode to use, "
        "and when to commit a trial.")


def offline(e):
    """Deterministic scripted policy mirroring autonomy.run_policy. NOT a Claude result."""
    r0 = e.execute("diagnose", {"coupon": "fiducial"})
    scores = r0["next_coupon_information_score"]
    e.execute("diagnose", {"coupon": max(scores, key=scores.get)})
    fc = e.execute("forecast", {})
    mode = "extrapolated" if fc.get("significant_drift") else "calibrated"
    a = e.execute("plan", {"mode": mode, "margin": 0.10, "robust": False})
    b = e.execute("plan", {"mode": mode, "margin": 0.10, "robust": True})
    best = max((a, b), key=lambda r: r.get("predicted_IoU_mean", -1))
    e.execute("trial", {"plan_id": best["plan_id"]})
    return e.execute("status", {})


def baseline_v1_style(e):
    """Control: one diagnostic, static calibrated plan, one trial (what v1 would do)."""
    e.execute("diagnose", {"coupon": "fiducial"})
    p = e.execute("plan", {"mode": "calibrated", "margin": 0.10, "robust": False})
    e.execute("trial", {"plan_id": p["plan_id"]})
    return e.execute("status", {})


def live(e, model, client=None, effort="medium", fallback=True):
    import anthropic
    if client is None:
        try:  # env var or `ant auth login` profile
            client = anthropic.Anthropic(max_retries=1, timeout=120)
        except anthropic.AnthropicError:
            key = getpass.getpass("Anthropic API key (hidden, not saved): ")
            if not key:
                raise RuntimeError("API key required")
            client = anthropic.Anthropic(api_key=key, max_retries=1, timeout=120)
    messages = [{"role": "user", "content": TASK}]
    usage, text, stops = [], [], []
    total = 0
    for _ in range(MAX_CALLS):
        kwargs = dict(model=model, max_tokens=8000, system=SYSTEM, tools=TOOLS, messages=messages,
                      output_config={"effort": effort})
        if fallback:
            response = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            response = client.messages.create(**kwargs)
        u = response.usage
        usage.append({"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                      "stop_reason": response.stop_reason, "model": getattr(response, "model", model)})
        total += u.input_tokens + u.output_tokens
        messages.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in response.content]})
        text.extend(b.text for b in response.content if b.type == "text")
        stops.append(response.stop_reason)
        if response.stop_reason in ("max_tokens", "refusal"):
            text.append(f"[run stopped: stop_reason={response.stop_reason}]")
            break
        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:
            break
        results = []
        for b in calls:
            result = e.execute(b.name, b.input)
            entry = {"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(result)}
            if "error" in result:
                entry["is_error"] = True
            results.append(entry)
        messages.append({"role": "user", "content": results})
        if total > TOKEN_BUDGET:
            text.append(f"[run stopped: token budget {TOKEN_BUDGET} exceeded]")
            break
    pin, pout = PRICE.get(model, (np.nan, np.nan))
    tin = sum(x["input_tokens"] for x in usage); tout = sum(x["output_tokens"] for x in usage)
    return {"model": model, "effort": effort, "server_side_fallback": fallback, "usage": usage,
            "total_input_tokens": tin, "total_output_tokens": tout,
            "estimated_cost_usd_list_price": round(tin / 1e6 * pin + tout / 1e6 * pout, 4),
            "assistant_text": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help=f"Billable: up to {MAX_CALLS} API calls, {TOKEN_BUDGET} token cap")
    ap.add_argument("--model", default=os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL))
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--no-fallback", action="store_true", help="Disable server-side refusal fallback")
    ap.add_argument("--scenario", choices=["drifting", "static"], default="drifting")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--family", choices=["lines", "dots", "rings", "bowtie"], default="dots")
    ap.add_argument("--policy", choices=["autonomous", "v1"], default="autonomous", help="offline policy")
    ap.add_argument("--output", default="agent_v2_run.json")
    a = ap.parse_args()
    e = ExperimentV2(a.seed, a.family, a.scenario)
    if a.live:
        outcome = live(e, a.model, effort=a.effort, fallback=not a.no_fallback)
        mode = "live_claude"
    else:
        outcome = {"result": (offline if a.policy == "autonomous" else baseline_v1_style)(e)}
        mode = f"deterministic_offline_{a.policy}_policy"
    payload = {"mode": mode, "simulation_only": True, "scenario": a.scenario, "seed": a.seed, "family": a.family,
               **outcome, "best_measured_trial": e.status()["best_trial"], "tool_transcript": e.log}
    Path(a.output).write_text(json.dumps(payload, indent=2, default=float))
    print(json.dumps({k: payload[k] for k in ("mode", "scenario", "seed", "best_measured_trial")}, indent=2, default=float))


if __name__ == "__main__":
    main()
