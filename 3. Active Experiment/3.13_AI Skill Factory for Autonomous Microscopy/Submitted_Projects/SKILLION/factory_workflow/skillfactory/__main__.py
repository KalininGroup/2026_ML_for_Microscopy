"""Command line.

    python -m skillfactory dashboard [--port 8765]             # live graph of the blocks (http://127.0.0.1:8765)
    python -m skillfactory demo                                # whole architecture with fake LLM + fake twin
    python -m skillfactory run --task tem_autofocus [--iters 6] [--seed-lessons-only] [--fake]
    python -m skillfactory run --task all
    python -m skillfactory check skill.py --task tem_autofocus # static rules only (free)
    python -m skillfactory metrics export [--run ID | --all] [--out metrics.csv]   # one row per frame
    python -m skillfactory metrics analyze [--task T] [--run ID | --all]          # metric vs ground truth
    python -m skillfactory validation list | run N [--real-llm] | ok N [--note ...] | reopen N
    python -m skillfactory report [--run RUN_ID | --all]       # cost-of-pass per task (default: latest run)
"""
from __future__ import annotations

import argparse
import os
import json
from pathlib import Path

from . import config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="skillfactory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dashboard"); d.add_argument("--port", type=int, default=8765)
    dm = sub.add_parser("demo"); dm.add_argument("--tasks", nargs="+", default=config.TASKS)
    r = sub.add_parser("run"); r.add_argument("--task", required=True); r.add_argument("--iters", type=int)
    r.add_argument("--fake", action="store_true"); r.add_argument("--via", choices=["api", "claude-code"], default=os.environ.get("FACTORY_VIA", "api"),
                                                         help="api: ANTHROPIC_API_KEY; claude-code: the local `claude` CLI and its subscription"); r.add_argument("--seed-lessons-only", action="store_true")
    r.add_argument("--select-seeds", action=argparse.BooleanOptionalAction, default=True,
                   help="pick train/val seeds from pools by the seed survey so every start condition is covered "
                        "(default; --no-select-seeds uses the fixed lists of config.Seeds)")
    r.add_argument("--chain-start", action=argparse.BooleanOptionalAction, default=True,
                   help="find_particles / raster_count: start every seed on a misaligned column (twin.randomize), "
                        "as on the official bench where the column is never reset (default)")
    r.add_argument("--start-from", type=Path, help="draft skill file, or folder of <task>.py drafts, evaluated as iteration 1")
    bn = sub.add_parser("bench", help="official bench on a skills folder, shown live on the dashboard")
    bn.add_argument("folder", type=Path); bn.add_argument("--tasks", nargs="+", default=config.TASKS)
    bn.add_argument("--seeds", type=int, default=5); bn.add_argument("--first-seed", type=int, default=1000)
    c = sub.add_parser("check"); c.add_argument("skill"); c.add_argument("--task")
    mt = sub.add_parser("metrics"); mt.add_argument("action", choices=["export", "analyze"])
    mt.add_argument("--run"); mt.add_argument("--all", action="store_true"); mt.add_argument("--task")
    mt.add_argument("--out", default="metrics.csv")
    va = sub.add_parser("validation"); va.add_argument("action", choices=["list", "run", "ok", "reopen"])
    va.add_argument("step", type=int, nargs="?"); va.add_argument("--note", default="")
    va.add_argument("--real-llm", action="store_true")
    rp = sub.add_parser("report"); rp.add_argument("--run"); rp.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    cfg = config.Config()

    if a.cmd == "dashboard":
        from .dashboard.server import serve
        serve(a.port)
    elif a.cmd in ("demo", "run"):
        from .orchestrator import run_all
        if a.cmd == "demo":
            cfg.fake = True
            cfg.seeds.holdout = (1000, 1001, 1002, 1003)
            from . import bus
            demo = config.RUNS / bus.RUN_ID                  # the demo never touches lessons.md or skills/
            demo.mkdir(parents=True, exist_ok=True)
            config.LESSONS = demo / "lessons.md"
            config.SKILLS_OUT = demo / "skills"
            tasks = a.tasks
        else:
            cfg.fake = a.fake
            if cfg.fake:                                     # a fake run must not touch lessons.md or out/ either
                from . import bus
                sandbox = config.RUNS / bus.RUN_ID
                sandbox.mkdir(parents=True, exist_ok=True)
                config.LESSONS = sandbox / "lessons.md"
                config.SKILLS_OUT = sandbox / "skills"
            tasks = config.TASKS if a.task == "all" else [a.task]
            if a.iters:
                cfg.budget.max_iterations = a.iters
            cfg.seeds.select = bool(getattr(a, "select_seeds", True))
            cfg.chain_start = bool(getattr(a, "chain_start", True))
        if cfg.fake:
            from .llm import FakeLLM
            llm = FakeLLM()
        elif getattr(a, "via", "api") == "claude-code":
            from .llm import ClaudeCodeLLM
            llm = ClaudeCodeLLM(cfg.model, cfg.effort)
        else:
            from .llm import ClaudeLLM
            llm = ClaudeLLM(cfg.model, cfg.effort)
        out = run_all(tasks, cfg, llm, getattr(a, "seed_lessons_only", False), getattr(a, "start_from", None))
        print(json.dumps(out, indent=1, default=str))
    elif a.cmd == "bench":
        import time
        from . import bus
        from .evaluator import evaluate
        seeds = list(range(a.first_seed, a.first_seed + a.seeds))
        bus.emit("orchestrator", None, "run_start", tasks=list(a.tasks), fake=False, model="bench (no LLM)")
        t0, rows = time.time(), []
        for t in a.tasks:
            f = a.folder / ("%s.py" % t)
            with bus.context(task=t, it=1):
                if not f.exists():
                    bus.status("orchestrator", "fail", "%s: no skill file" % t, stage="missing")
                    rows.append({"task": t, "missing": True}); continue
                bus.status("orchestrator", "busy", "%s: bench seeds %s" % (t, seeds), stage="bench")
                ev = evaluate(f.resolve(), t, seeds, config.RUNS / bus.RUN_ID / t, cfg, "bench")
                ok = ev["success_rate"] == 1.0
                bus.status("orchestrator", "ok" if ok else "fail", "%s: %d/%d, %.1f s" % (
                    t, round(ev["success_rate"] * len(seeds)), len(seeds), ev["mean_seconds"]), stage="bench done")
                rows.append({"task": t, "success_rate": ev["success_rate"], "mean_seconds": ev["mean_seconds"],
                             "score": ev["score"], "seeds": {r["seed"]: [r["ok"], r["seconds"], {k: v for k, v in r["check"].items() if k != "position_diagnostic"}]
                                                            for r in ev["runs"]}})
        bus.emit("orchestrator", None, "run_end", seconds=round(time.time() - t0, 1), frozen=[])
        print(json.dumps(rows, indent=1, default=float))
    elif a.cmd == "check":
        from .bundler import bundle
        from .static_check import violations
        errs = violations(bundle(Path(a.skill).read_text(), emit=False), a.task)
        print("ok" if not errs else "\n".join(errs))
    elif a.cmd == "metrics":
        from . import metrics
        from .tasks import TASKS
        if a.action == "export":
            n = metrics.export_csv(Path(a.out), a.run, a.all)
            print("%d frames -> %s" % (n, a.out))
        else:
            tasks = [a.task] if a.task else config.TASKS
            for t in tasks:
                rs = metrics.rows(a.run, a.all, task=t)
                cs = metrics.correlations(rs, TASKS[t]["truth_keys"], top=12)
                print("\n## %s: %d frames" % (t, len(rs)))
                for c in cs:
                    print("  %-26s vs %-18s rho=%+.2f  n=%d" % (c["metric"], c["truth"], c["rho"], c["n"]))
    elif a.cmd == "validation":
        from . import validation
        if a.action == "list":
            v = validation.view()
            for st in validation.STEPS:
                state = v["state"].get(str(st["id"]), {})
                mark = ("skipped" if st.get("skip") else "VALIDATED " + state.get("at", "") if state.get("status") == "validated"
                        else "UNDER REVIEW" if st["id"] == v["current"] else "to come")
                print("%2d  %-48s %s" % (st["id"], st["title"], mark))
        elif a.action == "run":
            from .steps import run
            run(a.step, a.real_llm)
        elif a.action == "ok":
            print(validation.validate(a.step, a.note))
        else:
            print(validation.reopen(a.step))
    elif a.cmd == "report":
        from .journal import report
        print(json.dumps(report(a.run, a.all), indent=1))


if __name__ == "__main__":
    main()
