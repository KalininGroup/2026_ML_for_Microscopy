"""Metalens experiments: plab.setup plus extra anchored markers (lens, test lattice, patch) for ground truth positions."""
import math, random, sys
sys.path.insert(0, "scripts")
import numpy as np
from plab import PAGE, pol
from semhunt.pagesim.tasks import PAGE_TASKS, LOCKED
from semhunt.tasks import TASKS, practice_start
from semhunt.instrument import Limits, Tracked
from semhunt.trace import Trace
from semhunt.scope import Scope

SCR = "scratch/ml"


def msetup(sim, key, seed, specimen="metalens", dust=0.0, hidden=None, start=True, size=None, astig=(0.0, 0.5), flaws=(), opts=None,
           anchors=("lens", "test_lattice")):
    pt, spec = PAGE_TASKS[key], TASKS[key]
    rng = random.Random(seed * 7919 + 13)
    hid = {"A0": pol(rng, *astig), "P0": pol(rng, 0.4, 0.55), "SC0": pol(rng, 0.4, 0.55), "G0": pol(rng, 0.33, 0.365),
           "GS0": pol(rng, 0.295, 0.35), "gunAligned": False}
    hid.update(hidden or {})
    st = practice_start(rng)
    st.update(gtX=0.0, gtY=0.0, gsX=0.0, gsY=0.0, apX=0.0, apY=0.0, scX=0.0, scY=0.0)
    fl = [pt.flaw] + [f for f in flaws if f != pt.flaw]
    defs = ([{"id": "target", "anchor": pt.anchor, "at": [0, 0, 0], "size": size or pt.size_um, "skip": [], "prims": []}] if pt.anchor else [])
    for a in anchors:
        defs.append({"id": a, "anchor": a, "at": [0, 0, 0], "size": 1.0, "skip": [], "prims": []})
    if "patch_unetched" in fl and "patch_unetched" not in anchors and not pt.anchor:
        defs.append({"id": "patch", "anchor": "patch_unetched", "at": [0, 0, 0], "size": 1.0, "skip": [], "prims": []})
    cfg = {"specimen": specimen, "seed32": int(seed), "dust": dust, "flaws": fl, "lock": LOCKED, "hidden": hid, "defects": defs}
    if opts:
        cfg["opts"] = dict(opts)
    if start:
        cfg["start"] = {"controls": st}
    sim.configure(cfg)
    m = sim.metrics()
    pts = {d["id"]: d["at"] for d in m["defects"]}
    chal = {"id": "page-" + spec.practice_id, "specimen": specimen, "answer": spec.answer, "timing": "simulated",
            "budget": {"time": 1200.0, "dose": None, "actions": 420, "attempts": 3},
            "answer_format": {"type": spec.answer, "tolerance": spec.tolerance}, "start": {"controls": st},
            "tolerance": spec.tolerance, "defect_id": "target", "truth_key": pt.truth_key, "seed": seed, "hidden": hid,
            "truth": {"params": m["truth"], "defects": m["defects"]}, "points": pts}
    sim.chal = chal
    return chal


def scope(sim, ch):
    t = Tracked(sim, Limits.from_challenge(ch), Trace(None), timing="simulated")
    return Scope(t, 1.0)
