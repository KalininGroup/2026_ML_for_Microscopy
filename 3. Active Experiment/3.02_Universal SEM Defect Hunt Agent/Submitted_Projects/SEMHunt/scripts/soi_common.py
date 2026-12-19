"""Helpers for the soimems experiments: configure with both anchored flaws so the truth of each is known."""
import sys
sys.path.insert(0, "scripts")
from plab import PAGE, setup

OTHER = {"gap-particle": ("pad_crack", "pad_crack"), "pad-crack": ("gap_particle", "gap_particle")}


def setup_both(sim, key, seed, size_other=0.3, **cfg):
    """plab.setup, plus a second anchored defect 'other' at the other soimems flaw (both flaws on)."""
    flaw, anchor = OTHER[key]
    orig = sim.configure

    def conf(c):
        c = dict(c)
        if flaw not in c["flaws"]:
            c["flaws"] = list(c["flaws"]) + [flaw]
        c["defects"] = list(c["defects"]) + [{"id": "other", "anchor": anchor, "at": [0, 0, 0], "size": size_other, "skip": [], "prims": []},
                                             {"id": "sensor", "anchor": "sensor", "at": [0, 0, 0], "size": 1.0, "skip": [], "prims": []}]
        return orig(c)

    sim.configure = conf
    try:
        ch = setup(sim, key, seed, **cfg)
    finally:
        sim.configure = orig
    ch["points"] = {d["id"]: d["at"] for d in ch["truth"]["defects"]}
    return ch
