"""Inject the server's fault locally: before the n-th frame the source is misaligned (gun tilt and shift moved, as
after the 84 s engine wait in the 16:27 practice run), and the run must recover. Usage: soi_gunfault.py task lo hi n"""
import sys, json
sys.path.insert(0, "scripts")
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run
from semhunt.scope import Scope
task, lo, hi, nth = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
orig = Scope.grab
state = {"n": 0}
def grab(self, why="", frames=1.0, _again=0):
    state["n"] += 1
    if state["n"] == nth:
        c = self.t.controls
        self.t.set(why="TEST: gun misaligned", gtX=float(c.get("gtX", 0)) + 0.45, gtY=float(c.get("gtY", 0)) - 0.3,
                   gsX=float(c.get("gsX", 0)) + 0.5)
    return orig(self, why, frames, _again)
Scope.grab = grab
cfg = {"dust": 1.0, "flaws": ["particle", "gap_particle" if task == "pad-crack" else "pad_crack"], "size": 0.5 if task == "pad-crack" else 0.3, "astig": [0.2, 0.7]}
with PageSim(PAGE) as sim:
    for seed in range(lo, hi + 1):
        state["n"] = 0
        r = local_run(sim, task, seed, **cfg)
        if r.get("traceback"): print(r["traceback"])
        err = r.get("error")
        print(f"{task} seed {seed} fault@frame {nth}: correct {r.get('correct')} err {None if err is None else round(err * 1e6, 3)}um actions {r['budget']['actions_used']} sim {r.get('sim_s')}", flush=True)
