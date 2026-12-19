"""Run one soimems task on one seed with frames saved, and print the trace decisions. Usage: soi_debug.py task seed '{cfg}'"""
import sys, json, os, glob
sys.path.insert(0, "scripts")
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run
from lab import preview
import numpy as np
from PIL import Image

ROOT = "scratch/soi/runs"
task, seed = sys.argv[1], int(sys.argv[2])
cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
with PageSim(PAGE) as sim:
    r = local_run(sim, task, seed, root=ROOT, **cfg)
print({k: r.get(k) for k in ("correct", "reason", "error", "sim_s")})
print("truth", json.dumps(r["truth"]["defects"]), json.dumps({k: r["truth"]["params"][k] for k in r["truth"]["params"]}))
if r.get("traceback"): print(r["traceback"])
run = sorted(glob.glob(f"{ROOT}/*-local{seed}-{task}"))[-1]
print("run", run)
for line in open(f"{run}/trace.jsonl"):
    d = json.loads(line)
    if d.get("type") == "decision" or "decision" in d.get("kind", ""):
        print(json.dumps(d)[:600])
