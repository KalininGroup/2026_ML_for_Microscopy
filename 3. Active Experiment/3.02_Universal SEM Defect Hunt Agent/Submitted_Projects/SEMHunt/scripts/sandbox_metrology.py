"""The five measurement protocols of solvers/metrology.py on the SERVER's renderer, without a score.

A sandbox session ("any public specimen and seed", no score, guide section 2) shows the specimen that the local
page builds from the same seed, so the local page gives the truth and the server gives the frames. Nothing is
submitted: the answer the protocol would send is caught and compared with the truth.

    SEMTWIN_API_KEY="$(cat ~/.semtwin_keys/claude-1.key)" PYTHONPATH=src:scripts SEMHUNT_PAGE=... \\
        python scripts/sandbox_metrology.py <task>[,<task>...] <first seed>-<last seed> [--out runs/sandbox-metrology]
"""
import argparse, json, os, sys, time

from plab import PAGE, PAGE_TASKS
from semhunt import client as cl
from semhunt.harness import run_on, solver_for
from semhunt.pagesim.page import PageSim
from semhunt.tasks import ALL


class NoSubmit:
    """A sandbox session with the run surface; ``submit`` is caught (a sandbox has no judge)."""

    def __init__(self, s):
        self.s, self.sent = s, None

    def __getattr__(self, name):
        return getattr(self.s, name)

    def submit(self, **answer):
        self.sent = answer
        return {"correct": None, "sandbox": True}


ap = argparse.ArgumentParser()
ap.add_argument("tasks"); ap.add_argument("seeds"); ap.add_argument("--out", default="runs/sandbox-metrology")
a = ap.parse_args()
SEEDS = [int(x) for x in a.seeds.split(",")] if "," in a.seeds else list(range(int(a.seeds.split("-")[0]), int(a.seeds.split("-")[-1]) + 1))     # a-b, or a list
os.makedirs(a.out, exist_ok=True)
rows = []
c = cl.connect()
print("stale sandbox sessions closed:", len(c.close_stale_sandboxes()), flush=True)
with PageSim(PAGE) as sim:
    for key in a.tasks.split(","):
        pt, spec = PAGE_TASKS[key], ALL[key]
        for seed in SEEDS:
            name = pt.specimens[0]
            sim.configure({"specimen": name, "seed32": seed, "dust": 1, "defects": []})
            truth = float(sim.metrics()["truth"][pt.truth_key])
            row = {"task": key, "specimen": name, "seed": seed, "truth": truth}
            s = None
            for go in range(4):               # a stalled line is not a result: try the session again
                try:
                    s = c.sandbox(name, seed)
                    break
                except Exception as e:
                    print("sandbox:", type(e).__name__, str(e)[:120], "retry", go + 1, flush=True)
                    time.sleep(5)
                    try:
                        c.close_stale_sandboxes()
                    except Exception:
                        pass
            if s is None:
                continue
            try:
                # A sandbox's panel meters are stale when it opens (Dec 16: wobble swing 0.9 px at open, 9.5 px
                # after 0.2 s; stigmator shift 58 px, then 0.5 px), and the column alignment starts from them. A
                # task's start read-outs are fresh (residual swing 0.1 to 0.5 px in every scored run).
                s.wait(0.3)
                inst = NoSubmit(s)
                ch = {"id": "sandbox", "specimen": name, "answer": spec.answer, "timing": "wall",
                      "budget": {"time": 600.0, "actions": 150, "attempts": 1}, "start": {"controls": s.get()}}
                t0 = time.time()
                out = run_on(inst, ch, key, os.path.join(a.out, f"{key}-{seed}"), solve=solver_for(key))
                sent = next(iter((inst.sent or {}).values()), None)
                row.update(ok=bool(out.get("ok")), reason=out.get("reason"), sent=sent, wall_s=round(time.time() - t0, 2),
                           calls=out.get("budget", {}).get("calls"), frames=out.get("budget", {}).get("images"),
                           rel=None if sent is None else (sent - truth) / truth)
            except Exception as e:
                row.update(ok=False, reason=f"{type(e).__name__}: {e}")
            finally:
                try:
                    s.close()
                except Exception as e:
                    print("close:", e)
            rows.append(row)
            print("%-18s %-9s seed %d | truth %.5g um | sent %s | rel %s | %s" % (
                key, name, seed, truth * 1e6, "-" if row.get("sent") is None else "%.5g um" % (row["sent"] * 1e6),
                "-" if row.get("rel") is None else "%+.3f %%" % (100 * row["rel"]), row.get("reason") or f"{row.get('wall_s')} s"), flush=True)
json.dump(rows, open(os.path.join(a.out, f"rows-{int(time.time())}.json"), "w"), indent=1)
