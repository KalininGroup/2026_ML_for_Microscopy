"""Local test bed helpers: the organizers' public simulator page, driven headless (no server contact)."""
import math, os, random
from pathlib import Path
import numpy as np
from semhunt.pagesim.page import PageSim
from semhunt.pagesim.tasks import PAGE_TASKS, LOCKED
from semhunt.tasks import ALL as TASKS, practice_start

PAGE = os.environ.get("SEMHUNT_PAGE") or str(Path(__file__).resolve().parents[1] / "third_party_page" / "index.html")


def pol(rng, lo, hi):
    a, m = rng.uniform(0, math.tau), rng.uniform(lo, hi)
    return [m * math.cos(a), m * math.sin(a)]


def setup(sim, key, seed, specimen=None, dust=0.0, hidden=None, start=True, size=None, astig=(0.0, 0.5), flaws=(), opts=None, start_controls=None):
    """Configure a guessed version of task ``key``. Returns the description (with ground truth under 'truth')."""
    pt, spec = PAGE_TASKS[key], TASKS[key]
    rng = random.Random(seed * 7919 + 13)
    specs = ("soimems", "asic", "metalens", "photonic") if key.startswith("particle") else pt.specimens
    name = specimen or specs[seed % len(specs)]
    hid = {"A0": pol(rng, *astig), "P0": pol(rng, 0.4, 0.55), "SC0": pol(rng, 0.4, 0.55), "G0": pol(rng, 0.33, 0.365),
           "GS0": pol(rng, 0.295, 0.35), "gunAligned": False}
    hid.update(hidden or {})
    st = practice_start(rng)
    st.update(gtX=0.0, gtY=0.0, gsX=0.0, gsY=0.0, apX=0.0, apY=0.0, scX=0.0, scY=0.0)
    st.update(start_controls or {})          # e.g. the start controls a server task record gives
    cfg = {"specimen": name, "seed32": int(seed), "dust": dust, "flaws": [f for f in [pt.flaw] + [f for f in flaws if f != pt.flaw] if f], "lock": LOCKED, "hidden": hid,
           "defects": ([{"id": "target", "anchor": pt.anchor, "at": [0, 0, 0], "size": size or pt.size_um, "skip": [], "prims": []}] if pt.anchor else [])}
    if opts:
        cfg["opts"] = dict(opts)
    if start:
        cfg["start"] = {"controls": st}
    sim.configure(cfg)
    m = sim.metrics()
    chal = {"id": "page-" + spec.practice_id, "specimen": name, "answer": spec.answer, "timing": "simulated",
            "budget": {"time": 1200.0, "dose": None, "actions": 420, "attempts": 3},
            "answer_format": {"type": spec.answer, "tolerance": spec.tolerance}, "start": {"controls": st},
            "tolerance": spec.tolerance, "defect_id": "target", "truth_key": pt.truth_key, "seed": seed, "hidden": hid,
            "truth": {"params": m["truth"], "defects": m["defects"]}}
    sim.chal = chal
    return chal


def frame(sim, margin=0.05):
    ro = sim.readouts()
    sim.wait(ro["frameTime"] + margin)
    return sim.image()
