"""Local page: the server fault of Dec 15 replayed. In the middle of a run the alignment controls go back to their
start values (as after the server replaced the engine page); the solver must notice and still answer correctly.

    python scripts/pexp10_reset.py <task> <seeds a-b> [after_n_frames]
"""
import sys, json
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt import harness
from semhunt.instrument import Tracked
task = sys.argv[1]; lo, _, hi = sys.argv[2].partition("-"); after = int(sys.argv[3]) if len(sys.argv) > 3 else 2
KEYS = ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY", "stigX", "stigY")
orig = Tracked.image
from semhunt.scope import Scope
_set0 = Tracked.set
restores = []
def _set(self, why="", **v):
    if why.startswith("controls restored"):
        restores.append(why)
    return _set0(self, why, **v)
Tracked.set = _set
ok = 0; n = 0
with PageSim(PAGE) as sim:
    for seed in range(int(lo), int(hi or lo) + 1):
        state = {"frames": 0, "done": False, "start": None}
        def image(self, why="", _st=state):
            if _st["start"] is None:
                _st["start"] = {k: 0.0 for k in KEYS}
            _st["frames"] += 1
            if _st["frames"] == after + 1 and not _st["done"]:
                _st["done"] = True
                self.inst.js("(v) => semApi.set(v)", dict(_st["start"]))      # behind the solver's back
            return orig(self, why)
        Tracked.image = image
        try:
            r = harness.local_run(sim, task, seed, dust=1.0, astig=[0.2, 0.7])
        finally:
            Tracked.image = orig
        n += 1; ok += bool(r.get("correct"))
        b = r["budget"]
        print("seed", seed, "OK " if r.get("correct") else "BAD", r.get("reason"), "error", r.get("error"), "actions", b["actions_used"], "frames", b.get("images"), "restores", len(restores), flush=True); restores.clear()
print(f"{ok}/{n} correct with a reset after frame {after}")
