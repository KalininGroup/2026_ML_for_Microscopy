"""Print the metalens truth parameters (lattice pitch, pillar diameter, cone angle) for seeds under a config.
Usage: ml_truth.py task seeds_csv cfg_json"""
import sys, json, math
sys.path.insert(0, "scripts")
from ml_common import msetup
from semhunt.pagesim.page import PageSim
from plab import PAGE
task, seeds, cfg = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], json.loads(sys.argv[3])
with PageSim(PAGE) as sim:
    for s in seeds:
        ch = msetup(sim, task, s, dust=cfg.get("dust", 0.0), flaws=cfg.get("flaws", ()), opts=cfg.get("opts"),
                    astig=tuple(cfg.get("astig", (0.0, 0.5))))
        tp = ch["truth"]["params"]
        print(s, "pitch", tp.get("lattice_period"), "d", tp.get("pillar_diameter"), "fill", round(tp["pillar_diameter"] / tp["lattice_period"], 3) if tp.get("lattice_period") else None,
              "cone", round(math.degrees(tp.get("cone_angle", 0)), 2), flush=True)
