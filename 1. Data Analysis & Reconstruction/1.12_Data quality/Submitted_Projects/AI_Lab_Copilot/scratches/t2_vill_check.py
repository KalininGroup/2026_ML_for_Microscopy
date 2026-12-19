"""Is our Villarrubia use an outer bound of the true tip (track T, T2)? Violations would point to a bug."""
import sys
import numpy as np
sys.path.insert(0, "results/track_t")
from t2_fair_eval import entry
from copilot.learned.tipnet import unpack_tip
from copilot.contracts import render_tip
from copilot.learned.data import KERNEL_HALF
for name, i in (("tune", 1), ("tune", 2), ("tune", 3), ("tune", 4), ("tune", 7), ("tune", 9)):
    for r in entry((name, i)):
        if r["vill_scan"] is None:
            continue
        true = render_tip(unpack_tip(r["tip"]), r["pixel"], KERNEL_HALF)
        for key in ("vill_window", "vill_scan"):
            v = r[key]
            m = true > -r["relief"]
            below = (v < true - 0.5) & m
            print(f"{r['entry']} cls {r['cls']} px {r['pixel']} rows {r['line'] - r['onset'] + 1:4d} {key:11s}: "
                  f"pixels below truth by > 0.5 nm: {below.sum():5d} of {m.sum():5d} touching; "
                  f"mean (estimate - truth) over touching pixels {np.mean(np.maximum(v, -r['relief'])[m] - true[m]):6.2f} nm; "
                  f"share still at 0 (unconstrained) {np.mean(v == 0):.2f}")
        break
