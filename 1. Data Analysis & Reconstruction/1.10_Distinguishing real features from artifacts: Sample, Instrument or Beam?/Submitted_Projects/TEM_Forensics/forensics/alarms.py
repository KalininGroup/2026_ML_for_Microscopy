"""Alarm timing on twin instrument series: is the instrument call made at the imposed onset frame, and when is the
first call made? Retrospective, out-of-fold, one fold assignment per series across all prefixes.

    python forensics/alarms.py outputs
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import META, SYN, cv_predict

OUT = Path(sys.argv[1])
calls = {}
for n in (2, 3, 4, 5):
    rows = [r for r in SYN if r["n"] == n]; y = np.array([META[r["case"]]["origin"] for r in rows])
    for r, p in zip(rows, cv_predict(rows, y, True)):
        calls.setdefault(r["case"], {})[n] = p == "instrument"
res = {"at_onset": 0, "first_exact": 0, "first_early": 0, "first_late": 0, "never": 0, "n_instrument": 0,
       "pre_event_prefix": 0, "premature": 0}
pol = {k: {"sample": 0, "beam": 0, "instrument_ever": 0} for k in ("first call", "two consecutive calls", "final only")}
for c, d in calls.items():
    m = META[c]; seq = [d[n] for n in (2, 3, 4, 5)]
    fire = {"first call": any(seq), "final only": seq[-1], "two consecutive calls": any(a and b for a, b in zip(seq, seq[1:]))}
    if m["origin"] == "instrument":
        on = m["onset"]; res["n_instrument"] += 1
        res["at_onset"] += int(d[on])
        first = next((n for n in (2, 3, 4, 5) if d[n]), None)
        if first is None: res["never"] += 1
        elif first == on: res["first_exact"] += 1
        elif first < on: res["first_early"] += 1
        else: res["first_late"] += 1
        if on > 2:
            res["pre_event_prefix"] += 1; res["premature"] += int(any(d[n] for n in range(2, on)))
        for k in pol: pol[k]["instrument_ever"] += int(fire[k])
    else:
        for k in pol: pol[k][m["origin"]] += int(fire[k])
res["policies"] = pol
res["n_sample"] = sum(META[c]["origin"] == "sample" for c in calls); res["n_beam"] = sum(META[c]["origin"] == "beam" for c in calls)
print(res); json.dump(res, open(OUT / "alarms.json", "w"), indent=1)
