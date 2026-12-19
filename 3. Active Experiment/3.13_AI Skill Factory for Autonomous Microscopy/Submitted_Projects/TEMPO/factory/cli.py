"""Single command-line entry point: ``python -m factory <command>``  (see ``python -m factory --help``)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__, config, diagnosis, evaluation, history, replay
from .config import Budget, ROOT, dump_json
from .exporter import export_skills
from .specs import SPECS


def _budget(a) -> Budget:
    return Budget(max_iterations=a.max_iterations, max_cost_usd=a.max_cost, max_wall_s=a.max_wall, patience=a.patience, max_repeats=a.max_repeats,
                  target_score=a.target_score)


def _add_loop_args(p):
    p.add_argument("--run-dir", type=Path, default=None, help="checkpoint/log directory (default runs/<timestamp>); reuse it with --resume")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run in --run-dir (candidates and budget are restored)")
    p.add_argument("--skills", type=Path, default=ROOT / "skills", help="baseline skill folder (default: skills/ = release V5.1)")
    p.add_argument("--profile", default=None, help="benchmark profile: public (default, public main 2286959) or pinned (historical d6834ac)")
    p.add_argument("--incumbent", type=Path, default=None, help="repair mode: start from this skill file instead of skills/<task>.py")
    p.add_argument("--propose", action="store_true", help="one 'propose' call (prompts/propose.txt) before each fresh generation")
    p.add_argument("--llm-diagnosis", action="store_true", help="one 'diagnose' call (prompts/diagnose.txt) ranks the hypotheses of each real failure")
    p.add_argument("--model", default=config.DEFAULT_MODEL)
    p.add_argument("--first-seed", type=int, default=1)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--regression-first-seed", type=int, default=41)
    p.add_argument("--regression-seeds", type=int, default=3)
    p.add_argument("--max-iterations", type=int, default=4)
    p.add_argument("--max-cost", type=float, default=2.0, help="estimated USD cap for the whole run")
    p.add_argument("--max-wall", type=float, default=3600.0, help="wall-clock seconds per task")
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--max-repeats", type=int, default=2)
    p.add_argument("--target-score", type=float, default=None)
    p.add_argument("--feedback", choices=["diagnosis", "raw", "none"], default="diagnosis")
    p.add_argument("--optimize", action="store_true", help="after convergence spend remaining budget on an optimisation prompt")
    p.add_argument("--parameter-repair", action="store_true", help="after the kernel loop, ask for up to 2 bounded adapter-parameter settings (fails closed)")
    p.add_argument("--dry-run", action="store_true", help="print the first prompt and the plan; make no model or simulator call")


def _make_factory(a):
    from .budget import CostLedger
    from .loop import Factory
    from .providers import AnthropicProvider
    from .simulator import EdmoreBackend
    run_dir = a.run_dir or ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    if (run_dir / "state.json").exists() and not a.resume:
        raise SystemExit(f"{run_dir} already has a checkpoint; pass --resume to continue it or choose a new --run-dir")
    ledger = CostLedger(run_dir / "ledger.sqlite3", a.max_cost)
    provider = AnthropicProvider(a.model, ledger)
    profile = config.active_profile(getattr(a, "profile", None))
    backend = EdmoreBackend(profile=profile)
    seeds = list(range(a.first_seed, a.first_seed + a.seeds))
    reg = list(range(a.regression_first_seed, a.regression_first_seed + a.regression_seeds)) if a.regression_seeds else []
    print(f"[factory] LIVE run: model={a.model} profile={profile} dev_seeds={seeds} regression_seeds={reg} run_dir={run_dir}")
    print("[factory] evidence_kind=live: new model calls (estimated cost, capped) and new simulator experiments")
    return Factory(run_dir, provider, backend, _budget(a), base_skills=a.skills, dev_seeds=seeds, regression_seeds=reg, ledger=ledger,
                   feedback=a.feedback, optimize=a.optimize, profile=profile, propose=getattr(a, "propose", False),
                   llm_diagnosis=getattr(a, "llm_diagnosis", False))


def cmd_doctor(a):
    from . import doctor
    return doctor.main()


def cmd_evaluate(a):
    from .simulator import EdmoreBackend
    seeds = config.check_seeds(range(a.first_seed, a.first_seed + a.seeds), a.partition)
    tasks = a.tasks or list(SPECS)
    be = EdmoreBackend(profile=config.active_profile(getattr(a, "profile", None)))
    if be.problems():
        print("Cannot evaluate: " + "; ".join(be.problems()) + "\nRun ./setup.sh, or `python -m factory replay` for offline evidence.")
        return 2
    print(f"[evaluate] LIVE simulator run: profile={be.profile} skills={a.skills} tasks={tasks} partition={a.partition} seeds={seeds}")
    res = be.run(a.skills, tasks, seeds, a.partition)
    from .scoring import recompute_result
    rc = recompute_result(dict(tasks=res["tasks"], score=res.get("score")))
    out = a.out or ROOT / "results" / "evaluations" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    dump_json(res, out / "result.json")
    dump_json({t: diagnosis.diagnose_task_result(t, b, (res.get("acquisitions") or {}).get(t)) for t, b in res["tasks"].items()}, out / "diagnosis.json")
    print(f"{'task':20} official  clean  mean_s  score")
    for t, s in rc["tasks"].items():
        print(f"{t:20} {s['official_passes']}/{s['n']}      {s['clean_passes']}/{s['n']}   {s['mean_seconds']:.1f}   {s['score']:.4f}")
    if rc["overall"] is not None:
        print(f"overall (mean of 5 tasks): {rc['overall']:.4f}   [partition={a.partition}; official passes and clean passes are separate columns]")
    print("saved:", out)
    return 0


def _live(a, mode, tasks):
    if a.dry_run:
        from . import prompts
        for t in tasks:
            prof = config.active_profile(getattr(a, "profile", None))
            print(f"=== DRY RUN {t} ({mode}); profile={prof}; budget={_budget(a).to_dict()}")
            print(prompts.generation_prompt(t, [], prof)[:1500])
        return 0
    try:
        fac = _make_factory(a)
    except RuntimeError as e:
        print("Cannot start live run:", e, "\nFor offline evidence run: python -m factory replay")
        return 2
    if fac.backend.problems():
        print("Simulator not available:", "; ".join(fac.backend.problems()), "\nRun ./setup.sh first.")
        return 2
    outs = []
    for t in tasks:
        start = Path(a.incumbent).read_text() if getattr(a, "incumbent", None) else None
        outs.append(fac.run_task(t, mode, start_source=start))
        print(json.dumps(outs[-1]))
        if getattr(a, "parameter_repair", False):
            print(json.dumps(fac.parameter_repair(t)))
    dump_json(dict(selected=fac.state["selected"], lineage=fac.memory.lineage()), fac.run_dir / "summary.json")
    return 0


def cmd_generate(a):
    return _live(a, "generate", [a.task])


def cmd_repair(a):
    return _live(a, "repair", [a.task])


def cmd_run(a):
    if not a.all and not a.task:
        print("use --all or --task T")
        return 2
    rc = _live(a, "generate", list(SPECS) if a.all else [a.task])
    return rc


def cmd_replay(a):
    out = ROOT / "runs" / "replay_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rep = replay.report(tasks=[a.task] if a.task else None, out=out)
    print(rep["note"], "\n")
    for c in rep["static_checks"]:
        print(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['check']} - {c['detail']}  {c['evidence']}")
    print()
    for t, r in rep["factory_replays"].items():
        print(f"Factory loop replay: {t}  -> stop_reason={r['result']['stop_reason']}, selected={r['result']['selected']['source']}")
        for c in r["candidates"]:
            tok = f"{c['tokens'][0]}+{c['tokens'][1]} tok" if c["tokens"][0] is not None else "tokens n/a"
            print(f"   {c['candidate_id']:28} {c['status']:20} {c['acceptance']:13} score={c['score'] if c['score'] is None else round(c['score'], 4)}  {','.join(c['codes']) or '-'}  ({tok}, {c['evidence_kind']})")
    print("\nreport saved:", out)
    return 0 if rep["all_checks_ok"] else 1


def cmd_export(a):
    m = export_skills(a.out, base=a.skills, run_dir=a.run_dir)
    for t, v in m.items():
        print(f"{t:20} {v['sha256'][:12]}  {v['origin']}  violations={v['violations']}")
    print("exported to", a.out, "(MANIFEST.json written; static contract check passed)")
    return 0


def cmd_history(a):
    from . import history_v5, provenance
    info = history.build()
    info["v5"] = history_v5.build()
    info["provenance"] = provenance.build()
    evaluation.write()
    print("rebuilt results/:", info)
    return 0


def cmd_compare(a):
    t = evaluation.write()
    if not a.run:
        for r in t["rows"]:
            print(f"{r['arm']} {r['task']:20} {r['status'][:70]}")
        print("\nwritten: results/comparison_AE.{json,csv}. Execute missing arms with: python -m factory compare --run D --live")
        return 0
    if not a.live:
        print("Refusing to run: arms D/E make paid API calls and use simulator time. Re-run with --live.")
        return 2
    cfg = evaluation.ARM_SETTINGS[a.run]
    a.max_iterations, a.max_cost = cfg["budget"].max_iterations, cfg["budget"].max_cost_usd
    a.feedback = cfg["feedback"]
    a.regression_seeds = a.regression_seeds if cfg["regression"] else 0
    a.run_dir = a.run_dir or ROOT / "results" / "ablation" / a.run
    tasks = [a.task] if a.task else list(SPECS)
    return _live(a, "generate", tasks)


def cmd_diagnose(a):
    d = json.loads(Path(a.result).read_text())
    d = d.get("official", d)
    out = {t: diagnosis.diagnose_task_result(t, b) for t, b in d["tasks"].items()}
    print(diagnosis.to_json(out))
    return 0


def cmd_review(a):
    from . import prompts
    from .providers import AnthropicProvider
    try:
        prov = AnthropicProvider(a.model)
    except RuntimeError as e:
        print(e)
        return 2
    src = a.file.read_text()
    c = prov.complete(prompts.render("review.txt", task_title=SPECS[a.task].title, kernel_doc=SPECS[a.task].kernel_doc, source=src), purpose="review", max_tokens=1200)
    print(c.text, f"\n[advisory only; {c.input_tokens}+{c.output_tokens} tokens; estimated ${c.estimated_usd:.5f}]")
    return 0


def cmd_dashboard(a):
    from . import dashboard
    extra = {a.key: a.extra} if a.extra else None
    ev = dashboard.build_evidence(extra=extra)
    dump_json(ev, ROOT / "results" / "dashboard_evidence.json")
    dashboard.embed(a.html, ev, a.out)
    print("dashboard evidence written to results/dashboard_evidence.json and embedded into", a.out)
    return 0


def cmd_c2_compat(a):
    if not a.live:
        print("c2-compat starts the twin twice (+ a calibration probe): re-run with --live. No model calls are made.")
        return 2
    from . import compat_repair
    seeds = list(range(a.first_seed, a.first_seed + a.seeds))
    rec = compat_repair.run(a.profile, seeds, seeds, a.incumbent, a.cross_profile, a.out)
    print(json.dumps({k: rec.get(k) for k in ("profile", "incumbent_summary", "calibration", "candidate_summary", "decision", "decision_reason", "cross_profile")}, default=str, indent=1))
    return 0


def cmd_lineage(a):
    from .memory import ExperimentMemory
    mem = ExperimentMemory(Path(a.run_dir) / "memory.json")
    if not mem.candidates:
        print(f"no candidates in {a.run_dir}/memory.json"); return 1
    lin = mem.lineage()

    def show(cid, depth):
        n = lin["nodes"][cid]
        print("  " * depth + f"{cid}  [{n['status']}/{n['acceptance']}]  score={n['official_score']}  {('fail: ' + str(n['failure_reason'])[:60]) if n['failure_reason'] else ''}")
        for ch in lin["children"].get(cid, []):
            show(ch, depth + 1)
    for r in lin["roots"]:
        show(r, 0)
    return 0


def cmd_demo(a):
    from . import demo
    return demo.main(live_twin=a.live_twin, profile=a.profile, task=a.task)


def cmd_ablation(a):
    from . import ablation
    p = ablation.plan(a.task, a.arms, a.iterations, a.arm_cap, a.total_cap, range(a.first_seed, a.first_seed + a.seeds), a.profile, a.name)
    print(json.dumps(p, indent=1))
    if not a.live:
        print("PLAN ONLY. This makes paid API calls (worst case above) and uses twin time: re-run with --live to execute.")
        return 0
    out = ablation.run(a.task, a.arms, a.iterations, a.arm_cap, a.total_cap, range(a.first_seed, a.first_seed + a.seeds), a.profile, a.name, a.model)
    evaluation.write()
    print(json.dumps(out, indent=1, default=str))
    return 0


def cmd_dashboard_v5(a):
    from . import dashboard_v5
    print("written:", dashboard_v5.build())
    return 0


def cmd_verify(a):
    rep = replay.verify_static()
    for c in rep:
        print(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['check']}: {c['detail']}")
    return 0 if all(c["ok"] for c in rep) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m factory", description=f"TEMPO AI skill factory v{__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check environment and evidence integrity").set_defaults(fn=cmd_doctor)
    p = sub.add_parser("evaluate", help="LIVE: score a skill folder with the official grader on the twin")
    p.add_argument("--skills", type=Path, default=ROOT / "skills")
    p.add_argument("--tasks", nargs="+", choices=list(SPECS))
    p.add_argument("--partition", choices=["dev", "validation"], default="dev")
    p.add_argument("--first-seed", type=int, default=1)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--out", type=Path)
    p.add_argument("--profile", default=None, help="benchmark profile: public (default) or pinned")
    p.set_defaults(fn=cmd_evaluate)
    for name, fn, h in (("generate", cmd_generate, "LIVE: generate a new kernel for one task"), ("repair", cmd_repair, "LIVE: diagnose the current skill and repair it")):
        p = sub.add_parser(name, help=h)
        p.add_argument("--task", required=True, choices=list(SPECS))
        _add_loop_args(p)
        p.set_defaults(fn=fn)
    p = sub.add_parser("run", help="LIVE: run the full loop for all tasks (or one)")
    p.add_argument("--all", action="store_true")
    p.add_argument("--task", choices=list(SPECS))
    _add_loop_args(p)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("replay", help="OFFLINE: replay the genuine recorded evidence; re-execute validation, composition, scoring, diagnosis, promotion")
    p.add_argument("--task", choices=list(SPECS))
    p.set_defaults(fn=cmd_replay)
    p = sub.add_parser("export", help="write the selected standalone skills + MANIFEST.json")
    p.add_argument("--out", type=Path, default=ROOT / "export" / "skills")
    p.add_argument("--skills", type=Path, default=ROOT / "skills")
    p.add_argument("--run-dir", type=Path, default=None, help="use the selections recorded in this factory run")
    p.set_defaults(fn=cmd_export)
    sub.add_parser("history", help="rebuild results/*.csv|json from experiments/").set_defaults(fn=cmd_history)
    p = sub.add_parser("compare", help="five-arm comparison table (A-E); --run X --live executes a missing arm")
    p.add_argument("--run", choices=["B", "C", "D", "E"])
    p.add_argument("--live", action="store_true")
    p.add_argument("--task", choices=list(SPECS))
    _add_loop_args(p)
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("diagnose", help="OFFLINE: structured diagnosis JSON for an official-format result file")
    p.add_argument("result", type=Path)
    p.set_defaults(fn=cmd_diagnose)
    p = sub.add_parser("review", help="LIVE, advisory: ask the model to critique a kernel (never used for promotion)")
    p.add_argument("--task", required=True, choices=list(SPECS))
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--model", default=config.DEFAULT_MODEL)
    p.set_defaults(fn=cmd_review)
    p = sub.add_parser("dashboard", help="LEGACY: embed evidence JSON into the archived pre-TEMPO dashboard (needs --html); use dashboard-v5 for TEMPO-Dashboard.html")
    p.add_argument("--html", type=Path, default=ROOT / "dashboard" / "PARALLAX-Demo.html")
    p.add_argument("--out", type=Path, default=ROOT / "dashboard" / "PARALLAX-Demo.html")
    p.add_argument("--key", default="v5_groups")
    p.add_argument("--extra", type=Path, nargs="*", help="official-format result files for the new dataset (one file per group)")
    p.set_defaults(fn=cmd_dashboard)
    sub.add_parser("verify", help="OFFLINE: integrity checks only").set_defaults(fn=cmd_verify)
    p = sub.add_parser("c2-compat", help="LIVE twin, no LLM: diagnose the C2 skill on a profile, calibrate the walk target, deterministic repair, promote/reject")
    p.add_argument("--live", action="store_true")
    p.add_argument("--profile", default=None)
    p.add_argument("--first-seed", type=int, default=1)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--incumbent", type=Path, default=None, help="default: releases/V5/skills/center_c2_aperture.py")
    p.add_argument("--cross-profile", action="store_true", help="also evaluate the candidate on the other profile")
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(fn=cmd_c2_compat)
    sub.add_parser("dashboard-v5", help="OFFLINE: rebuild dashboard/TEMPO-Dashboard.html from results/ and experiments/").set_defaults(fn=cmd_dashboard_v5)
    sub.add_parser("dashboard-tempo", help="alias of dashboard-v5").set_defaults(fn=cmd_dashboard_v5)
    p = sub.add_parser("lineage", help="OFFLINE: print the candidate ancestry tree of a factory run")
    p.add_argument("--run-dir", type=Path, required=True)
    p.set_defaults(fn=cmd_lineage)
    p = sub.add_parser("demo", help="single-command failure -> diagnosis -> repair -> re-evaluation -> decision walkthrough (offline; --live-twin adds a real twin run)")
    p.add_argument("--live-twin", action="store_true")
    p.add_argument("--profile", default=None)
    p.add_argument("--task", default="center_c2_aperture", choices=list(SPECS), help="task for --live-twin (recorded model replies, live twin)")
    p.set_defaults(fn=cmd_demo)
    p = sub.add_parser("ablation", help="controlled A-E autonomy ablation; prints the plan, executes only with --live (paid)")
    p.add_argument("--pilot", action="store_true", help="low-cost pilot defaults (eucentric_height, 3 iterations, $0.25/arm, $1.00 total)")
    p.add_argument("--live", action="store_true")
    p.add_argument("--task", default="eucentric_height", choices=list(SPECS))
    p.add_argument("--arms", nargs="+", default=["A", "B", "C", "D", "E"], choices=["A", "B", "C", "D", "E"])
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--arm-cap", type=float, default=0.25)
    p.add_argument("--total-cap", type=float, default=1.00)
    p.add_argument("--first-seed", type=int, default=1)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--profile", default=None)
    p.add_argument("--name", default="pilot")
    p.add_argument("--model", default=config.DEFAULT_MODEL)
    p.set_defaults(fn=cmd_ablation)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except config.SeedPolicyError as e:
        print("SEED POLICY:", e)
        return 3


if __name__ == "__main__":
    sys.exit(main())
