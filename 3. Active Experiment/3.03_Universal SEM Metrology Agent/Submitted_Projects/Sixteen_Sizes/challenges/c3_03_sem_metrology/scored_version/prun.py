"""Practice samples with the fast client. The answer is sent up to three times, moved by chosen parts of the tolerance:
this brackets our own error on that sample (measured quantities only).   python prun.py TASK --n 3 --tag x [--steps 1.5 1 .5]"""
import argparse, json, math, time, traceback
from pathlib import Path
import fastscope, hunt
from semlib.scope import patient
OUT = Path(__file__).resolve().parents[1]
TOL = {"hunt-particle-size": .04, "hunt-patch-unetched": .03, "hunt-cone-angle": .1}
a = argparse.ArgumentParser(); a.add_argument("task"); a.add_argument("--n", type=int, default=1); a.add_argument("--tag", default="dev")
a.add_argument("--steps", type=float, nargs="*", default=[0.]); a.add_argument("--key", default="semtwin_32_teo-agent.json"); a = a.parse_args()
for _ in range(a.n):
    log = OUT / "runs" / a.tag / f"{a.task}_{time.strftime('%m%d_%H%M%S')}"
    m = fastscope.open_practice(a.task, a.key, log=log); row = dict(task=a.task, tag=a.tag, log=log.name, start=time.strftime("%F %T"))
    m.study = True
    try:
        ans = {k: float(v) for k, v in hunt.SOLVERS[a.task](m).items()}; m.flush()
        used = patient(m.s.state)["run"]; row.update(answer=ans, t=used["time_used"], sim=used["sim_used"], actions=used["actions_used"], real=time.time() - m.wall0)
        row["think"] = sum(x[2] for x in m.trace); row["waits"] = len(m.trace); row["tries"] = []
        for s in a.steps:
            sent = dict(value=ans["value"] * (1 + s * TOL[a.task])) if "value" in ans else ans
            r = patient(lambda: m.s.submit(**sent)); row["tries"].append((s, r["correct"], r["reason"]))
            if r["correct"] or r["status"] != "open": break
    except Exception as e:
        traceback.print_exc(); row["error"] = f"{type(e).__name__}: {e}"
    finally:
        try: m.close()
        except Exception as e: print("close", e)
    (log / "trace.json").write_text(json.dumps(m.trace)) if log.exists() else None
    with open(OUT / "runs.jsonl", "a") as f: f.write(json.dumps(row) + "\n")
    print("RESULT", json.dumps(row), flush=True)
