"""Local twin of a repeated-frame run: how do the fitted cone and gain change with exposure of one field?"""
import sys, glob
sys.path.insert(0, "scratch")
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run, warm
from drift_probe import repeating
import subprocess

pitch, fill, cone = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
root = "scratch/dose_local"
with PageSim(PAGE) as sim:
    r = local_run(sim, "cone-angle", 77, root=root, dust=0.0, astig=(0.545, 0.545), opts={"test_pitch": pitch, "test_fill": fill, "cone_deg": cone},
                  solve=repeating(warm("cone-angle"), "pillars", 3))
    print(r.get("correct"), (r.get("fit") or {}).get("cone"))
print(sorted(glob.glob(root + "/*cone-angle"))[-1])
