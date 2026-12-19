"""Local page: where the client's own time goes in one run (the server counts it). python scripts/pprof.py <task> <seed> [cfg json]"""
import sys, json, cProfile, pstats, time
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run
task, seed = sys.argv[1], int(sys.argv[2]); cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {"dust": 1.0, "astig": [0.2, 0.7]}
root = sys.argv[4] if len(sys.argv) > 4 else None
with PageSim(PAGE) as sim:
    local_run(sim, task, seed + 1000, **cfg)          # warm caches and imports
    pr = cProfile.Profile(); t0 = time.time(); pr.enable()
    r = local_run(sim, task, seed, root=root, **cfg)
    pr.disable(); wall = time.time() - t0
st = pstats.Stats(pr); st.sort_stats("cumulative")
rows = []
for (fn, line, name), (cc, nc, tt, ct, callers) in st.stats.items():
    if "semhunt" in fn or "scripts" in fn:
        rows.append((ct, tt, nc, fn.split("semhunt/")[-1] + ":" + name))
page = sum(ct for ct, tt, nc, n in rows if n.startswith("pagesim/page.py:") and n.split(":")[1] in ("set", "wait", "image", "state", "readouts", "submit", "js"))
print("ok", r.get("correct"), "wall %.2f s" % wall)
for ct, tt, nc, n in sorted(rows, reverse=True)[:32]:
    print("%7.3f %7.3f %5d  %s" % (ct, tt, nc, n))
