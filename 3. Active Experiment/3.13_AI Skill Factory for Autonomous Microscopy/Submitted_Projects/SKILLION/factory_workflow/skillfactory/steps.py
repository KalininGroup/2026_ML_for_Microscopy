"""Runners of the validation steps (validation.py): each one runs the real code of ONE step, on its own, prints what
goes in and what comes out, and emits its events in a run of its own so the dashboard animates exactly that step.

    python -m skillfactory validation run 4
    python -m skillfactory validation run 5 --real-llm     # real Claude call (costs money, needs credentials)

Nothing here writes to lessons.md or skills/: outputs go to runs/validation/stepNN/."""
from __future__ import annotations

import contextlib
import json
import shutil
import socket
import textwrap
from pathlib import Path

from . import bus, config, validation

TASK = "tem_autofocus"
EXAMPLE = config.MLM3 / "skill_factory" / "example_skills" / "tem_autofocus.py"
GOOD = '''SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "validation placeholder", "parameters": {}}


def run(microscope):
    return {}
'''


def out_dir(step: int) -> Path:
    d = config.RUNS / "validation" / ("step%02d" % step)
    d.mkdir(parents=True, exist_ok=True)
    return d


def h(title: str):
    print("\n" + "=" * 100 + "\n" + title + "\n" + "=" * 100, flush=True)


def show(label: str, text: str, width: int = 110, limit: int = 80):
    lines = str(text).splitlines() or [""]
    print("--- %s (%d lines)" % (label, len(lines)), flush=True)
    for l in lines[:limit]:
        print("    " + (l if len(l) <= width else l[:width] + " …"))
    if len(lines) > limit:
        print("    … (%d more lines)" % (len(lines) - limit))
    print(flush=True)


def need_twin(port=7524):
    with socket.socket() as s:
        s.settimeout(1)
        if s.connect_ex(("127.0.0.1", port)) != 0:
            raise SystemExit("The TEM twin is not listening on port %d: start it (see Setup.md)." % port)


def new_events(since: int) -> list[dict]:
    return [e for e in bus.events(bus.RUN_ID)][since:]


@contextlib.contextmanager
def session(step: int, cfg=None):
    """A run on the bus for this step: the dashboard follows it."""
    s = validation.BY_ID[step]
    h("STEP %d: %s" % (step, s["title"]))
    print("Check      : " + textwrap.fill(s["check"], 105, subsequent_indent="             "))
    print("Files      : " + ", ".join(s["files"]))
    print("Run        : %s" % bus.RUN_ID, flush=True)
    bus.emit("orchestrator", None, "run_start", tasks=[TASK], fake=bool(cfg and cfg.fake), validation_step=step,
             model="validation step %d" % step)
    try:
        with bus.context(task=TASK):
            yield
    finally:
        bus.emit("orchestrator", None, "run_end", seconds=0, frozen=[], validation_step=step)
        evs = [e for e in bus.events(bus.RUN_ID) if e["kind"] not in ("run_start", "run_end")]
        edges = {}
        for e in evs:
            if e.get("dst"):
                k = "%s → %s (%s)" % (e["src"], e["dst"], e["kind"])
                edges[k] = edges.get(k, 0) + 1
        h("Interactions emitted on the bus during step %d" % step)
        for k, n in edges.items():
            print("  %4d × %s" % (n, k))
        print("  (%d events in total, %d of them state changes)" % (len(evs), sum(e["kind"] == "status" for e in evs)))


# ---------------------------------------------------------------------------------------------------------- steps
def step1(cfg, **_):
    from .llm import FakeLLM
    from .orchestrator import run_all
    h("Config created by the command")
    print(json.dumps({"model": cfg.model, "effort": cfg.effort, "port": cfg.port, "fake": cfg.fake,
                      "seeds": cfg.seeds.__dict__, "budget": cfg.budget.__dict__,
                      "events": str(bus.path()), "lessons": str(config.LESSONS), "skills_out": str(config.SKILLS_OUT)},
                     indent=1, default=list))
    cfg.budget.max_iterations = 0                         # open the run and the task, no iteration
    h("run_all([%s]) with a budget of 0 iterations: opens the run and the task, nothing else" % TASK)
    run_all([TASK], cfg, FakeLLM())
    h("Lines written to events.jsonl for this run")
    for e in bus.events(bus.RUN_ID):
        print("  " + json.dumps(e, ensure_ascii=False)[:180])


def step2(cfg, **_):
    from .tasks import TASKS, describe
    with session(2, cfg):
        bus.emit("orchestrator", "prompt", "build")
        text = describe(TASK)
        show("text supplied by the Tasks block for %s" % TASK, text)
        show("raw specification (tasks.py)", json.dumps(TASKS[TASK], indent=1, ensure_ascii=False))


def step3(cfg, **_):
    from . import memory
    with session(3, cfg):
        print("File: %s" % config.LESSONS)
        show("memory.relevant(%s): all lessons" % TASK, memory.relevant(TASK))
        show("memory.relevant(%s, seed_only=True): seed lessons only" % TASK, memory.relevant(TASK, True))


def step4(cfg, **_):
    from . import prompts
    with session(4, cfg):
        bus.emit("orchestrator", "prompt", "build")
        content = prompts.build(TASK, [], None, None, None, cfg)
        show("SYSTEM PROMPT (identical for every call, cached)", prompts.SYSTEM)
        show("USER MESSAGE (1st iteration)", content[0]["text"])
        print("message blocks: %s" % [c["type"] for c in content])
        (out_dir(4) / "prompt_it1.json").write_text(json.dumps(content, indent=1, ensure_ascii=False))


def step5(cfg, real_llm=False, **_):
    from . import prompts
    from .llm import ClaudeLLM, FakeLLM
    with session(5, cfg):
        content = prompts.build(TASK, [], None, None, None, cfg)
        llm = ClaudeLLM(cfg.model, cfg.effort) if real_llm else FakeLLM(latency=1.0)
        print("LLM used: %s" % ("Claude %s, effort %s" % (cfg.model, cfg.effort) if real_llm else
                                     "FakeLLM (no network call; --real-llm for Claude)"))
        answer = llm.ask(prompts.SYSTEM, content)
        show("ANSWER", answer)
        ev = [e for e in bus.events(bus.RUN_ID) if e["kind"] == "answer"][-1]
        from .journal import usd
        print("logged event: %s" % json.dumps({k: ev[k] for k in ev if k not in ("ts", "run")}))
        print("estimated cost of the call: $%.4f" % usd(ev))
        (out_dir(5) / "answer.md").write_text(answer)


def step6(cfg, **_):
    from . import static_check
    from .orchestrator import parse
    answer = (out_dir(5) / "answer.md").read_text() if (out_dir(5) / "answer.md").exists() else \
        "<analysis>a</analysis>\n<code>```python\n%s```</code>\n<lesson scope=\"task\">l</lesson>" % GOOD
    with session(6, cfg):
        code, (lesson, scope), analysis = parse(answer)
        print("Answer split: analysis=%r | lesson=%r (scope %s) | code=%d lines"
              % (analysis[:60], lesson[:60], scope, code.count("\n") + 1 if code else 0))
        cases = {
            "code from the answer (step 5)": code,
            "forbidden import": GOOD.replace("def run", "import requests\n\n\ndef run"),
            "reads the ground truth": GOOD.replace("return {}", 'return microscope.service.autoscript.server.'
                                                        'configuration.get_value("twin.metrics")'),
            "wrong task": GOOD.replace('"task": "tem_autofocus"', '"task": "raster_count"'),
            "no run()": GOOD.split("def run")[0],
            "syntax error": GOOD.replace("return {}", "return {"),
        }
        for name, src in cases.items():
            bus.emit("orchestrator", "static_check", "code", case=name)
            errs = static_check.check(src, TASK)
            print("  %-32s -> %s" % (name, "OK (to the bundler)" if not errs else "REJECTED: " + " | ".join(errs)))


def step7(cfg, **_):
    from . import static_check
    from .bundler import bundle
    src = GOOD.replace("SKILL =", "from skillkit import diagnose\n\nSKILL =")
    with session(7, cfg):
        print("As in the orchestrator: the code is first bundled silently, then the static check runs on the bundled "
              "file.")
        print("check of the raw (unbundled) code: %s" % (static_check.violations(src, TASK) or "OK"))
        bus.emit("orchestrator", "static_check", "code")
        assert not static_check.check(bundle(src, emit=False), TASK)
        out = bundle(src)
        print("before: %d lines, import: %s" % (src.count("\n"), "from skillkit import" in src))
        from .bundler import _IMPORT
        print("after: %d lines, import line left: %s, kit inlined: %d time(s)"
              % (out.count("\n"), bool(_IMPORT.search(out)), out.count("# ---- skillkit (inlined) ----")))
        print("two imports -> kit inlined %d time(s)" % bundle(src.replace("SKILL =", "from skillkit import beam\n\nSKILL ="),
                                                             emit=False).count("# ---- skillkit (inlined) ----"))
        print("no import -> file unchanged: %s" % (bundle(GOOD, emit=False) == GOOD))
        errs = static_check.violations(out, TASK)
        print("static check of the delivered file: %s" % ("OK" if not errs else errs))
        (out_dir(7) / "bundled.py").write_text(out)
        print("file: %s" % (out_dir(7) / "bundled.py"))


def step8(cfg, **_):
    from .evaluator import evaluate
    d = out_dir(8)
    cfg.fake = True
    cases = {
        "crashes at load": ("raise RuntimeError('boom at import')\n" + GOOD, 240),
        "exceeds the time limit (sleeps 90 s, limit 3 s/seed)": (GOOD.replace("return {}", "import time\n    time.sleep(90)\n    return {}"), 3),
        "normal skill": (GOOD, 240),
    }
    with session(8, cfg):
        for i, (name, (src, timeout)) in enumerate(cases.items()):
            p = d / ("case%d.py" % i)
            p.write_text(src)
            cfg.budget.per_seed_timeout_s = timeout
            import time as _t
            t0 = _t.time()
            ev = evaluate(p, TASK, [1], d / ("case%d" % i), cfg, "smoke")
            print("  (effective limit of the child process: %.0f s = limit x seeds + 60; actual duration %.0f s)"
                  % (timeout * 1 + 60, _t.time() - t0))
            print("  %-52s -> success %.0f %% | fatal: %s" % (name, 100 * ev["success_rate"],
                                                             (ev.get("fatal") or "-").splitlines()[-1][:110]))
        child = [e for e in bus.events(bus.RUN_ID) if e.get("stage") == "smoke" and e["src"] in ("twin", "guard")]
        print("\nevents written by the child processes in this run: %d (same run %s)" % (len(child), bus.RUN_ID))
        print("(simulated twin here: step 9 moves to the real twin)")


def step9(cfg, **_):
    import contextlib as cl
    import io
    import sys
    need_twin(cfg.port)
    sys.path.insert(0, str(config.MLM3))
    with cl.redirect_stdout(io.StringIO()):
        from mlm3 import skills
    m = skills.connect(cfg.port)
    with session(9, cfg):
        for seed in (1, 2):
            bus.emit("evaluator", "twin", "prepare", seed=seed)
            params, truth = skills.prepare(m, TASK, seed)
            t = skills.metrics(m)
            p = m.specimen.stage.position
            print("  seed %d: params=%s | truth before: defocus %.0f nm, height %.2f µm | stage x=%.0f nm y=%.0f nm"
                  " | magnification %s" % (seed, params, t["defocus_nm"], t["eucentricZ_um"], p.x * 1e9, p.y * 1e9,
                                           m.optics.magnification.value.nominal))
        print("\nSame seed, same start? Replaying seed 1:")
        skills.prepare(m, TASK, 1)
        print("  seed 1: defocus %.0f nm" % skills.metrics(m)["defocus_nm"])


def step10(cfg, **_):
    import contextlib as cl
    import importlib.util
    import io
    import sys
    from .guard import GuardError, Recorder, wrap
    need_twin(cfg.port)
    sys.path.insert(0, str(config.MLM3))
    with cl.redirect_stdout(io.StringIO()):
        from mlm3 import skills
    m = skills.connect(cfg.port)
    spec = importlib.util.spec_from_file_location("ex", str(EXAMPLE))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with session(10, cfg):
        skills.prepare(m, TASK, 1)
        rec = Recorder()
        bus.emit("evaluator", "guard", "run_skill", seed=1)
        out = mod.run(wrap(m, rec))
        s = rec.summary()
        print("example skill through the guard: returned %s" % out)
        print("AutoScript calls: %s" % json.dumps(s["calls"]))
        print("seconds per call: %s" % json.dumps(s["seconds_by_call"]))
        print("first 10 traced events:")
        for e in s["trace"][:10]:
            print("   t=%5.2f %-4s %-40s %s" % (e["t"], e["kind"], e["path"], e["detail"]))
        print("\nSkill that tries to read the ground truth (the static check would already reject it; here we test the "
              "guard at run time):")
        bus.emit("evaluator", "guard", "run_skill", seed=1, case="cheating")
        try:
            wrap(m, Recorder()).service.autoscript.server.configuration.get_value("twin.metrics")
            print("  NOT BLOCKED: problem")
        except GuardError as e:
            print("  blocked: %s" % e)


def _real_eval(step, cfg, seeds, skill=EXAMPLE, stage="train"):
    from .bundler import bundle
    from .evaluator import evaluate
    need_twin(cfg.port)
    d = out_dir(step)
    p = d / "skill_bundled.py"
    p.write_text(bundle(Path(skill).read_text(), emit=False))
    ev = evaluate(p, TASK, seeds, d / "eval", cfg, stage)
    shutil.copy(d / "eval" / "eval.json", d / "eval.json") if (d / "eval" / "eval.json").exists() else None
    return ev


def step12(cfg, **_):
    with session(12, cfg):
        with bus.context(it=0):
            ev = _real_eval(12, cfg, [1])
        for r in ev["runs"]:
            print("seed %d: %s in %.1f s | bench verdict: %s" % (r["seed"], "OK" if r["ok"] else "FAIL",
                                                                    r["seconds"], r["check"]))
            print("  truth before: defocus %.0f nm | after: %.1f nm" % (r["truth_before"]["defocus_nm"],
                                                                         r["truth_after"]["defocus_nm"]))
            print("  skill returned: %s | exception: %s" % (r["result"], r["error"]))
            print("  trace: %d events, calls %s" % (r["trace"]["n_events"], r["trace"]["calls"]))
            print("  thumbnails: %d" % len(r["thumbnails"]))
        print("\nsuccess rate %.0f %% | mean time %.1f s | score %.3f = success / (1 + time/300)"
              % (100 * ev["success_rate"], ev["mean_seconds"], ev["score"]))
        print("full report: %s" % (out_dir(12) / "eval.json"))


def step13(cfg, **_):
    from . import feedback
    p = out_dir(12) / "eval.json"
    if not p.exists():
        raise SystemExit("Run step 12 first (it produces the report read here).")
    ev = json.loads(p.read_text())
    with session(13, cfg):
        bus.emit("evaluator", "feedback", "report", stage="train", success_rate=ev["success_rate"])
        d = feedback.digest(ev, TASK)
        print("summary for the orchestrator: %s" % d)
        show("TEXT READ BY CLAUDE", feedback.text(ev, TASK), limit=60)
        imgs = feedback.images(ev, cfg.budget.images_in_feedback)
        print("attached images: %d (%s)" % (sum(b["type"] == "image" for b in imgs),
                                            [b["text"] for b in imgs if b["type"] == "text"]))


def step14(cfg, **_):
    from .bundler import bundle
    from .orchestrator import Orchestrator
    need_twin(cfg.port)
    d = out_dir(14)
    with session(14, cfg):
        o = Orchestrator(TASK, cfg, None)
        for name, src in (("skill that does nothing (must stop at smoke)", GOOD),
                          ("example skill (must pass smoke, then train)", EXAMPLE.read_text())):
            p = d / ("skill_%d.py" % len(name))
            p.write_text(bundle(src, emit=False))
            with bus.context(it=0):
                ev, stage = o.assess(p, 0)
            print("  %-50s -> stage reached: %-5s | seeds played %s | success %.0f %% | %.1f s"
                  % (name, stage, ev["seeds"], 100 * ev["success_rate"], ev["mean_seconds"]))
            (d / ("eval_%s.json" % stage)).write_text(json.dumps(ev, default=float))


def step15(cfg, **_):
    from . import memory
    from .selector import Selector
    d = out_dir(15)
    shutil.copy(config.LESSONS, d / "lessons_copy.md")
    config.LESSONS = d / "lessons_copy.md"
    with session(15, cfg):
        sel = Selector(cfg, TASK)
        for it, rate, secs in ((1, 0.4, 20.0), (2, 0.8, 30.0), (3, 0.6, 10.0), (4, 0.8, 15.0)):
            ev = {"success_rate": rate, "mean_seconds": secs, "score": rate / (1 + secs / 300)}
            bus.emit("orchestrator", "selector", "candidate", success_rate=rate)
            better = sel.offer(it, Path("it%d" % it), "code %d" % it, ev, "train")
            print("  it%d: success %.0f %%, %.0f s -> %-9s | best = it%d" % (it, 100 * rate, secs,
                                                                             "best" if better else "discarded",
                                                                             sel.best["it"]))
        before = config.LESSONS.read_text()
        bus.emit("orchestrator", "memory", "lesson", scope="task")
        memory.add(TASK, "Contrast is minimal at Gaussian focus on a thin specimen.", "task", "tem_autofocus it4 train 80%")
        bus.emit("orchestrator", "memory", "lesson", scope="global")
        memory.add(TASK, "Validation lesson in the Global section.", "global", "tem_autofocus it4 train 80%")
        memory.add(TASK, "Contrast is minimal at Gaussian focus on a thin specimen.", "task", "doublon")
        after = config.LESSONS.read_text()
        import difflib
        show("lessons.md (copy): differences", "\n".join(difflib.unified_diff(before.splitlines(),
                                                                               after.splitlines(), lineterm="", n=1)))
        print("(the duplicate was not added; the real lessons.md is not modified)")


def step16(cfg, **_):
    from .selector import Selector
    with session(16, cfg):
        runs = lambda *d: [{"seed": k + 1, "ok": abs(x) < 50, "check": {"defocus_nm": x}} for k, x in enumerate(d)]
        for label, rate, stage, rs in (("best: smoke 0 %", 0.0, "smoke", []), ("best: train 80 %", 0.8, "train", []),
                                       ("best: train 100 %, margin", 1.0, "train", runs(-8, 12, 20)),
                                       ("best: train 100 %, thin", 1.0, "train", runs(-8, 12, 46))):
            sel = Selector(cfg, TASK)
            sel.offer(1, Path("x"), "c", {"success_rate": rate, "mean_seconds": 12, "score": rate, "runs": rs}, stage)
            nxt = sel.decide()
            print("  %-28s -> decision: %s" % (label, nxt))
            if nxt == "harden":
                print("      " + sel.harden_note()[:160] + "...")
            if nxt == "tune":
                from . import optimizer
                optimizer.tune(None, "c", {}, cfg)
                print("      optimizer called (stub: returns the skill unchanged)")


def step17(cfg, **_):
    from . import prompts
    p = out_dir(14) / "eval_smoke.json"
    if not p.exists():
        raise SystemExit("Run step 14 first (it produces the failed evaluation read here).")
    ev = json.loads(p.read_text())
    best_p = out_dir(14) / "eval_train.json"
    best = None
    if best_p.exists():
        best = {"it": 1, "code": EXAMPLE.read_text(), "ev": json.loads(best_p.read_text()), "stage": "train"}
    history = [{"it": 1, "summary": "train: success 100%, 12.0 s. example skill"},
               {"it": 2, "summary": "smoke: success 0%, 0.0 s. placeholder"}]
    with session(17, cfg):
        bus.emit("orchestrator", "prompt", "build")
        content = prompts.build(TASK, history, GOOD, ev, best, cfg)
        show("USER MESSAGE (repair iteration)", content[0]["text"], limit=120)
        print("message blocks: %s" % [c["type"] for c in content])


def step18(cfg, **_):
    from .bundler import bundle
    from .freezer import freeze
    need_twin(cfg.port)
    d = out_dir(18)
    config.SKILLS_OUT = d / "skills"
    cfg.seeds.val, cfg.seeds.holdout = (101, 102), (1000, 1001)
    p = d / "it01" / "skill_bundled.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(bundle(EXAMPLE.read_text(), emit=False))
    print("reduced seeds for the validation: val %s, holdout %s; delivered to %s (not to skills/)"
          % (cfg.seeds.val, cfg.seeds.holdout, config.SKILLS_OUT))
    with session(18, cfg):
        best = {"it": 1, "path": p, "code": EXAMPLE.read_text(), "ev": {"success_rate": 1.0}, "stage": "train"}
        bus.emit("selector", "freezer", "best", it=1)
        out = freeze(TASK, best, cfg, d)
        print("result: %s" % json.dumps(out, default=str))
        f = config.SKILLS_OUT / ("%s.py" % TASK)
        if f.exists():
            print("delivered file: %s (%d lines), identical to the bundled skill: %s"
                  % (f, f.read_text().count("\n"), f.read_text() == p.read_text()))


def step19(cfg, **_):
    from .journal import report
    runs = [e["run"] for e in bus.events() if e.get("kind") == "run_start" and e.get("validation_step") == 18]
    with session(19, cfg):
        if not runs:
            print("No run of step 18: run it first.")
            return
        print("cost of the step 18 run (%s), recomputed from its events:" % runs[-1])
        print(json.dumps(report(runs[-1]), indent=1))


def step20(cfg, **_):
    from .llm import FakeLLM
    from .orchestrator import Orchestrator
    need_twin(cfg.port)
    d = out_dir(20)
    shutil.copy(config.LESSONS, d / "lessons_copy.md")
    config.LESSONS, config.SKILLS_OUT = d / "lessons_copy.md", d / "skills"
    cfg.budget.max_iterations = 3
    print("Full loop, real twin, FakeLLM, budget 3 iterations, lessons and skills in %s" % d)
    with session(20, cfg):
        out = Orchestrator(TASK, cfg, FakeLLM(latency=1.0)).run()
        print("result: %s" % out)


RUNNERS = {k: v for k, v in globals().items() if k.startswith("step") and k[4:].isdigit()}


def run(step: int, real_llm: bool = False):
    s = validation.BY_ID.get(step)
    if s is None:
        raise SystemExit("unknown step: %d" % step)
    if s.get("skip"):
        raise SystemExit("step %d skipped (%s)" % (step, s["title"]))
    fn = RUNNERS.get("step%d" % step)
    if fn is None:
        raise SystemExit("no runner for step %d" % step)
    cfg = config.Config()
    fn(cfg, real_llm=real_llm)
