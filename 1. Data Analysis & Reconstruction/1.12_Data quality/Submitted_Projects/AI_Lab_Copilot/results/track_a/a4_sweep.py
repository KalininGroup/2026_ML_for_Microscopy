import copilot.official.scoring
import sys, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
def one(entry):
    import copilot.official.scoring
    from copilot.tracker.tracker import two_event_scan, TipTracker, _run
    s = two_event_scan(entry); t0=time.perf_counter()
    trk = TipTracker(); recs, msgs = _run(trk, s["header"], s["trace"], s["retrace"])
    return entry, s["kind"], s["header"].pixel_size_nm, [e.line for e in trk.events], [round(t.radius_nm,1) if t else None for t in trk.segment_tips], round(time.perf_counter()-t0,1)
if __name__ == "__main__":
    ents=[2,12,22,32,42,52,7,17,27,37,47,57]
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(one, ents): print(*r, flush=True)
