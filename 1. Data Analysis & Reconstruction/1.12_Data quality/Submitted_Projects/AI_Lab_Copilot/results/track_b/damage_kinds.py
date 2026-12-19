"""Fracture, double tip and debris on the MCP demo's surfaces (our loop, 3 Hz, change at line 200 of 512): is the event
found, and is the tip grade given after fractures and withheld after double tips and debris?

    conda run -n microhack python results/track_b/damage_kinds.py 400 424         (first seed, end; about 1 min)

Run of 2026-12-15, seeds 400-423, tracker 4107cb6: event in 22 / 1 / 24 of 24 (fracture / double tip / debris).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from copilot import contracts as c
TIPS = {"fracture": lambda r: c.TipParams(radius_nm=r.uniform(10, 30)),
        "double": lambda r: c.TipParams(lobes=(c.Lobe(r.choice([-1, 1]) * r.uniform(5, 30), r.uniform(-20, 20), r.uniform(0, 3), 2.0, kind="apex"),)),
        "debris": lambda r: c.TipParams(radius_nm=r.uniform(8, 20), lobes=(c.Lobe(r.uniform(15, 35), r.uniform(-12, 12), r.uniform(0.3, 1.2), r.uniform(10, 40), r.uniform(5, 15), r.uniform(-30, 30)),))}
def job(a):
    kind, seed = a
    from copilot.mcp.real import real_parts, spike_surface, _SCENE
    from copilot.samples.scan import sample_world
    new = TIPS[kind](np.random.default_rng([seed, 9]))
    w = sample_world(spike_surface((512, 512), 1.0, seed, _SCENE), [c.NOMINAL_TIP] * 200 + [new] * 312, pixel_size_nm=1.0, line_rate_hz=3.0, scan_seed=seed)
    mk, q, pl = real_parts(); t = mk(w.header)
    for x in (t, q, pl): x.reset(w.header)
    last, ev, graded, with_, rises, prev = None, [], 0, 0, 0, False
    for k in range(512):
        last = w.step(pl.plan(k, last)); tr = t.step(last); pl.observe(tr)
        r = q(last, tr, 0.75, w.header.nominal_tip); ev += [(e.line, e.kind) for e in tr.events]
        rises += r.alarm and not prev; prev = r.alarm
        if ev and r.parts.get("scored_at") == k:
            graded += r.tip is not None; with_ += "event of kind" in r.parts["tip_state"]
    return kind, seed, ev, graded, with_, rises
if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    with ProcessPoolExecutor(8) as p: rows = list(p.map(job, [(k, s) for k in TIPS for s in range(a, b)]))
    for k in TIPS:
        z = [r for r in rows if r[0] == k]
        print(f"{k:9s} scans {len(z)}, event after the change {sum(any(e[0] >= 200 for e in r[2]) for r in z)}, more than one event {sum(len(r[2]) > 1 for r in z)}; "
              f"scans with a grade {sum(r[3] > 0 for r in z)}, only graded {sum(r[3] > 0 and r[4] == 0 for r in z)}, only withheld {sum(r[4] > 0 and r[3] == 0 for r in z)}; alarms per scan {[r[5] for r in z]}")