"""Exercise gap-particle's fallback chain: CONFIRM_MIN is raised so that no check confirms (then the closer survey runs
and the best unconfirmed view is submitted). Usage: soi_fallback.py seed_lo seed_hi [confirm_min]"""
import sys, json
sys.path.insert(0, "scripts")
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run
from semhunt.solvers import gap_particle as gp
gp.CONFIRM_MIN = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
cfg = {"dust": 1.0, "flaws": ["particle", "pad_crack"], "size": 0.3, "astig": [0.2, 0.7]}
with PageSim(PAGE) as sim:
    for seed in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
        r = local_run(sim, "gap-particle", seed, **cfg)
        if r.get("traceback"): print(r["traceback"])
        err = r.get("error")
        print(f"seed {seed} correct {r.get('correct')} reason {r.get('reason')} err {None if err is None else round(err * 1e6, 3)}um "
              f"how {r.get('how')} actions {r['budget']['actions_used']} images {r['budget'].get('images')} sim {r.get('sim_s')} tiles {r.get('tiles')}", flush=True)
