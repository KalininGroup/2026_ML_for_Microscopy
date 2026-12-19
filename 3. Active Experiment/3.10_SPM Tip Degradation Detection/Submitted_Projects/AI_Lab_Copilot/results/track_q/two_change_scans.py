"""Tip grade per segment on 12 scans with two tip changes (needs AUBURN_ROOT).
conda run -n microhack python results/track_q/two_change_scans.py <repo root> [model_v1.npz]

Analysis script as used on 2026-12-15 (track Q), kept for reruns."""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from copilot import contracts as c
from copilot.official import datasets
from copilot.quality.segments import score_segments
from copilot.tracker.tracker import CHANGES, TipTracker, two_event_scan
MODEL = sys.argv[2] if len(sys.argv) > 2 else None      # tip alarm file (default: the one in use)
for entry in range(0, 12):
    s = two_event_scan(entry); h = s["header"]; S = datasets._sim(True)[0]
    refs = [np.asarray(S.generate_surface(s["kind"], seed=k, pixel_size_nm=h.pixel_size_nm), dtype=float) for k in (9001, 9002)]
    t = score_segments(s["trace"], s["retrace"], h, refs, tips=[c.TipParams(radius_nm=r) for r in s["true_radii"]], starts=[0, *CHANGES])["segments"]
    e = score_segments(s["trace"], s["retrace"], h, refs, tracker=TipTracker(model=MODEL))["segments"]
    print(entry, s["kind"], f"{h.pixel_size_nm:g} nm/px | true tip grades", [round(x["tip"], 2) for x in t], "within", [round(x["within"], 2) for x in t], "| tracker", [(x["first_line"], x["tip_estimate"] and round(x["tip_estimate"].radius_nm, 1), round(x["tip_confidence"], 2), round(x.get("tip", float("nan")), 2)) for x in e], flush=True)
