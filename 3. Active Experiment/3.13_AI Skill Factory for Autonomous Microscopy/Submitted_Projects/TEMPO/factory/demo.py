"""Single-command walkthrough of the failure -> diagnosis -> repair -> re-evaluation -> decision workflow.

Offline (default, ~10 s, no key, no twin): three GENUINE recorded traces, with every deterministic stage re-executed now:
  1. height pilot     : historical Claude call that chose a bounded recovery measurement   (results/repair_trace_height_pilot.json)
  2. C2 kernel chain  : historical Claude generation + 2 repairs judged by the oracle; re-judged now on both benchmark profiles
  3. C2 compatibility : live twin record from 2026-12-17 (deterministic calibration repair, no LLM)
--live-twin: additionally re-runs the factory loop for C2 with the RECORDED model replies against the LIVE twin of the chosen
profile (evidence_kind: replayed model + live simulator). Needs ./setup.sh; no API key; no spending.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import config, diagnosis
from .config import ROOT, dump_json

TAGR, TAGL = "[RECORDED]", "[RE-EXECUTED NOW]"


def _p(*a):
    print(*a, flush=True)


def height_pilot_trace(write: bool = True) -> dict:
    from .promotion import promote
    from .scoring import summarize_runs
    from .config import Budget
    ev = json.loads((ROOT / "experiments" / "pilot" / "dashboard_evidence.json").read_text())["height_repair_pilot"]
    b, r = ev["baseline"], ev["retry1"]
    ans = json.loads(r["answer"])
    allowed_t, allowed_d = (4, 5, 6, 8), (-8, -6, -4, 4, 6, 8)
    valid = isinstance(ans, list) and len(ans) == 2 and all(isinstance(v, int) for v in ans) and ans[0] in allowed_t and ans[1] in allowed_d and ans != [4, 0]
    sb, sr = summarize_runs(b["height"]["runs"]), summarize_runs(r["height"]["runs"])
    promoted, why = promote(dict(clean_rate=sb["clean_rate"], score=sb["score"]), sr, Budget())
    fail = b["height"]["runs"][2]
    trace = dict(
        title="Historical Claude-assisted repair of a eucentric-height failure (development pilot; NOT the source of the V4/V5 controllers)",
        evidence_file="experiments/pilot/dashboard_evidence.json", evidence_kind="historical",
        initial_algorithm=dict(description="team-engineered height controller: first image pair at +/-4 mrad tilt, zero defocus; raises when no reliable parallax peak is found",
                               source_file="UNAVAILABLE - the pilot's controller source was not archived; the dashboard evidence records only results, prompt and reply",
                               source_sha256=None),
        observed_failure=dict(seed=fail["seed"], error=fail["error"], start_um=fail["start_um"], end_um=fail["end_um"],
                              explanation="no move was made, so the residual equals the start error 0.5425 um > 0.5 um threshold"),
        baseline=dict(runs=b["height"]["runs"], frames=b["frames"], summary=sb),
        numerical_feedback_sent=json.loads(r["sent_prompt"].split("Numeric observations ")[1].split(" Prior retries")[0]),
        exact_prompt=r["sent_prompt"], model_response=r["answer"], model_identity=r["model_id"],
        token_usage=r["usage"], estimated_cost_usd=r["estimated_usd"], cost_basis="estimate: 369 in x $2/Mtok + 8 out x $10/Mtok (no billed amount)",
        validation_of_proposed_action=dict(allowed_tilt_mrad=allowed_t, allowed_defocus_um=allowed_d, answer=ans, valid=valid, re_executed_now=True),
        updated_algorithm=dict(description=f"same controller + one bounded retry at tilt {ans[0]} mrad, defocus {ans[1]} um before any Z move",
                               source_file="UNAVAILABLE (not archived)", source_sha256=None),
        reevaluation=dict(runs=r["height"]["runs"], frames=r["frames"], summary=sr, note="seed-6 start differs slightly between runs (0.5425 vs 0.5403 um): separate sessions"),
        acceptance=dict(decision="promoted" if promoted else "rejected", reason=why, rule="factory.promotion.promote (deterministic; re-executed now)"),
        limitations=["n = 3 seeds (4-6), development data", "the model chose 2 integers from a human-defined set; adapter, guards and allowed values are human-written",
                     "did not generate the final V4 or V5 controllers", "source files of baseline/updated controller are unavailable"])
    if write:
        dump_json(trace, ROOT / "results" / "repair_trace_height_pilot.json")
    return trace


def c2_chain(profile_names=("pinned-d6834ac", "public-2286959")) -> list[dict]:
    from .sandbox import check_kernel
    from .parsing import extract_code
    out = []
    base = ROOT / "experiments" / "refined_factory" / "records" / "full-01" / "center_c2_aperture"
    for n in (1, 2, 3):
        d = base / str(n)
        u = json.loads((d / "usage.json").read_text())
        row = dict(attempt=n, kind="generation" if n == 1 else "repair", model=u["model_id"], input_tokens=u["usage"]["prompt_tokens"],
                   output_tokens=u["usage"]["completion_tokens"], estimated_usd=u["estimated_usd"],
                   recorded_failure=(d / "failure.txt").read_text().strip() if (d / "failure.txt").exists() else None)
        for pr in profile_names:
            try:
                chk = check_kernel("center_c2_aperture", extract_code((d / "proposal.txt").read_text()), profile=pr)
                row[f"oracle_{pr}"] = "pass" if chk["ok"] else f"reject {chk.get('code')}"
            except Exception as e:
                row[f"oracle_{pr}"] = f"parse error {e}"[:60]
        out.append(row)
    return out


def main(live_twin: bool = False, profile: str | None = None, task: str = "center_c2_aperture") -> int:
    _p("=" * 100)
    _p("TEMPO - failure -> diagnosis -> repair -> re-evaluation -> decision")
    _p("Evidence tags: " + TAGR + " = from an earlier real run; " + TAGL + " = deterministic stage executed on this machine now.")
    _p("=" * 100)
    t = height_pilot_trace()
    _p("\n[1] Historical Claude-assisted height repair (development pilot)")
    _p(f"  {TAGR} baseline seeds 4-6: " + ", ".join(f"s{r['seed']} {'ok' if r['ok'] else 'FAIL'} end={r['end_um']:+.4f} um" for r in t["baseline"]["runs"]))
    _p(f"  {TAGR} failure: {t['observed_failure']['error']}  residual {t['observed_failure']['end_um']:.5f} um (threshold 0.5)")
    _p(f"  {TAGL} diagnosis codes: {sorted({d['code'] for d in diagnosis.diagnose_run('eucentric_height', t['baseline']['runs'][2])})}")
    _p(f"  {TAGR} prompt ({t['token_usage']['prompt_tokens']} tokens) -> {t['model_identity']} replied {t['model_response']!r} "
       f"({t['token_usage']['completion_tokens']} tokens, est. ${t['estimated_cost_usd']:.6f})")
    _p(f"  {TAGL} validation of the proposed action against the allowed sets: {'VALID' if t['validation_of_proposed_action']['valid'] else 'INVALID'}")
    _p(f"  {TAGR} re-evaluation: " + ", ".join(f"s{r['seed']} {'ok' if r['ok'] else 'FAIL'} end={r['end_um']:+.4f} um" for r in t["reevaluation"]["runs"]))
    _p(f"  {TAGL} deterministic acceptance: {t['acceptance']['decision']} ({t['acceptance']['reason']})")
    _p("  limits: n=3; model chose 2 bounded integers; controller sources not archived; not the origin of V4/V5.")
    _p("\n[2] Historical C2 kernel chain (Claude wrote choose(); oracle judged it) - re-judged now on BOTH benchmark profiles")
    for r in c2_chain():
        _p(f"  {TAGR} attempt {r['attempt']} ({r['kind']}, {r['input_tokens']}+{r['output_tokens']} tok) | {TAGL} oracle pinned: {r['oracle_pinned-d6834ac']:<26} public: {r['oracle_public-2286959']}")
    _p("  -> the recorded model-written kernel encodes the OLD walk target; the profile-aware oracle now rejects it on public main.")
    rec_p = ROOT / "experiments" / "compat_20261217" / "c2compat_live_run" / "record.json"
    _p("\n[3] C2 benchmark-compatibility repair on the live twin (2026-12-17; deterministic, no LLM)")
    if rec_p.exists():
        rec = json.loads(rec_p.read_text())
        s, c = rec["incumbent_summary"], rec["candidate_summary"]
        _p(f"  {TAGR} profile {rec['profile']} (MLM3 {rec['upstream_commits']['MLM3_Challenges'][:7]}, EDMORE {rec['upstream_commits']['EDMORE'][:7]})")
        _p(f"  {TAGR} V5 C2 incumbent: {s['official_passes']}/{s['n']} passes; diagnosis {rec['incumbent_codes']}")
        _p(f"  {TAGR} factory-side calibration: centred-aperture walk {[round(v, 1) for v in rec['calibration']['walk_target_median']]} nm/unit -> target {rec['calibration']['rounded_target_nm']}")
        _p(f"  {TAGR} candidate {rec['candidate_sha256'][:12]}: {c['official_passes']}/{c['n']} passes, score {c['score']:.4f} -> {rec['decision']} ({rec['decision_reason']})")
        if rec.get("cross_profile", {}).get("summary"):
            x = rec["cross_profile"]["summary"]
            _p(f"  {TAGR} same candidate on {rec['cross_profile']['profile']}: {x['official_passes']}/{x['n']} -> the target is specific to the benchmark revision (docs/COMPATIBILITY.md)")
    else:
        _p("  (no record yet: run  python -m factory c2-compat --live --cross-profile)")
    if live_twin:
        _p(f"\n[4] LIVE twin + RECORDED model replies: factory loop for {task}")
        from .budget import CostLedger  # noqa: F401
        from .config import Budget
        from .loop import Factory
        from .providers import ReplayProvider
        from .replay import recorded_replies
        from .simulator import EdmoreBackend
        from .adapters import make_adapter_from_skill
        prof = config.active_profile(profile)
        be = EdmoreBackend(profile=prof)
        if be.problems():
            _p("  twin not set up: " + "; ".join(be.problems()))
            return 2
        run = ROOT / "runs" / f"demo-{task}-{prof}-{time.strftime('%Y%m%d-%H%M%S')}"
        fac = Factory(run, ReplayProvider(recorded_replies()), be, Budget(max_iterations=4, patience=3, max_repeats=3), regression_seeds=[],
                      dev_seeds=(1, 2, 3), algorithm_version="demo-replayed-model-live-twin", profile=prof, log=lambda *_: None)
        fac.adapters[task] = make_adapter_from_skill((ROOT / "experiments" / "refined_factory" / "records" / "full-01" / "merged" / f"{task}.py").read_text())
        out = fac.run_task(task, "generate")
        for c in fac.memory.for_task(task):
            _p(f"  {c['candidate_id']}: {c['status']:<20} {c['acceptance']:<16} score={c['official_score']}  sim_s={c['simulator_time_s']}  {str(c['failure_reason'] or '')[:70]}")
        _p(f"  stop: {out['stop_reason']}   run dir: {run}")
    _p("\nTrace written: results/repair_trace_height_pilot.json")
    return 0
