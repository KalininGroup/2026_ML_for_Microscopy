"""One local run of an asic solver with its trace and frames saved. usage: asic_run1.py TASK SEED ['{cfg}']"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run
key, seed = sys.argv[1], int(sys.argv[2])
cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
root = "scratch/asic/runs"
with PageSim(PAGE) as sim:
    r = local_run(sim, key, seed, root=root, **cfg)
    m = sim.metrics()
print(json.dumps({k: r.get(k) for k in ("correct", "reason", "error", "answer", "sim_s")}, default=str))
print("truth", m["defects"], {k: v for k, v in m["truth"].items() if k[:2] in ("cr", "sh", "m3", "m4")})
print("budget", {k: r["budget"][k] for k in ("actions_used", "images", "sim_s", "wall_s")}, "astig-left", m.get("residual", {}).get("astig"))
if r.get("traceback"): print(r["traceback"])
