"""Local page: one run with saved frames and the solver's decisions printed. python scripts/ptrace.py <task> <seed> '<cfg json>' <out dir>"""
import sys, glob, json, os
import numpy as np
from PIL import Image
from plab import PAGE
from lab import preview
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run
task, seed = sys.argv[1], int(sys.argv[2]); cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
out = sys.argv[4] if len(sys.argv) > 4 else "scratch/trace"
os.makedirs(out, exist_ok=True)
with PageSim(PAGE) as sim:
    r = local_run(sim, task, seed, root=out, **cfg)
d = sorted(glob.glob(out + f"/*local{seed}-*"))[-1]
print(r["reason"], "answer", r.get("answer"), "truth", [round(v, 2) for v in (r["truth"]["defects"][0]["at"] if r["truth"]["defects"] else [])], {k: v for k, v in r["truth"]["params"].items() if not isinstance(v, (list, dict))})
for e in (json.loads(l) for l in open(d + "/trace.jsonl")):
    if e["type"] == "decision":
        print("  ", e["stage"], "|", e["message"], json.dumps({k: v for k, v in e["data"].items() if k != "radii"})[:420])
if r.get("traceback"): print(r["traceback"])
for f in sorted(glob.glob(d + "/frames/*.png")):
    if not f.endswith("_p.png"):
        preview(np.asarray(Image.open(f)).astype(float), f.replace(".png", "_p.png"))
print(d)
