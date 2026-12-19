"""Calibrate a measured answer (cone-angle or patch-unetched) against the server's truth with practice runs (zero points).

A practice session allows three answers. The solver runs as usual; its answer v is sent first multiplied by
factors that the server can only accept if the truth lies on one side of v, then v itself. An answer s is
accepted when |s - truth| <= tol * truth, i.e. truth in [s / (1 + tol), s / (1 - tol)].

cone-angle (tol 10 %):
  default  1.111 v, 0.89 v, v      -> v more than 1 % low / more than 1.1 % high / within
  --fine   1.105 v, 0.895 v, v     -> v more than 0.45 % low / more than 0.56 % high / within
  --high   0.85 v, 0.87 v, 0.89 v  -> v high by >= 5.9 % / 3.4-5.9 % / 1.1-3.4 % / (all refused) less
patch-unetched (tol 3 %), --task patch-unetched:
  1.0322 v, 0.9681 v, v            -> v more than 0.21 % low / more than 0.19 % high / within

Sessions that refuse all three answers end unsolved and show in runs/ledger.jsonl as failed practice runs.
Practice ids only, through harness.practice_run. Usage: ml_probe.py [n] [--fine|--high] [--task patch-unetched]
"""
import sys, json, time, glob
import importlib
from semhunt import harness

task = "cone-angle"
if "--task" in sys.argv:
    i = sys.argv.index("--task")
    task = sys.argv[i + 1]
    del sys.argv[i:i + 2]
assert task in ("cone-angle", "patch-unetched")
PROBES = (("v low by >1%", 1.111), ("v high by >1.1%", 0.89), ("v within", 1.0))
if "--fine" in sys.argv:
    sys.argv.remove("--fine")
    PROBES = (("v low by >0.45%", 1.105), ("v high by >0.56%", 0.895), ("v within -0.45..+0.56%", 1.0))
if "--high" in sys.argv:
    sys.argv.remove("--high")
    PROBES = (("v high by >=5.9%", 0.85), ("v high by 3.4-5.9%", 0.87), ("v high by 1.1-3.4%", 0.89))
if task == "patch-unetched":
    PROBES = (("v low by >0.21%", 1.0322), ("v high by >0.19%", 0.9681), ("v within -0.21..+0.19%", 1.0))
solver = importlib.import_module("semhunt.solvers." + ("cone" if task == "cone-angle" else "patch"))


def probing_solve(sc, ch, rec):
    orig = sc.submit_value

    def sub(value, why=""):
        rec["v"] = float(value)
        r = None
        for label, s in PROBES:
            r = orig(value * s, why=f"calibration answer x{s}")
            if (r or {}).get("correct"):
                rec["class"] = label
                break
        else:
            rec["class"] = "all three refused"
        return r

    sc.submit_value = sub
    return solver.solve(sc, ch)


n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
harness.warm(task)
for i in range(n):
    rec = {}
    r = harness.practice_run(task, solve=lambda sc, ch: probing_solve(sc, ch, rec))
    fit = {}
    folder = max(glob.glob(f"runs/*-practice-{task}"), default=None)
    if folder:
        for line in open(f"{folder}/trace.jsonl"):
            e = json.loads(line)
            if e.get("message") in ("bank fit", "close-up fit"):
                fit = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e["data"].items()
                       if k in ("frames", "pitch_um", "rad", "cone", "blur", "cost", "gain", "sides", "scale")}
    shown = "%.3f deg" % (rec.get("v", float("nan")) * 57.29578) if task == "cone-angle" else "%.4f um" % (rec.get("v", float("nan")) * 1e6)
    print(time.strftime("%H:%M:%S"), task, shown, "|", rec.get("class"), "|", fit, "|", r.get("reason"), "|", folder, flush=True)
