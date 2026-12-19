import copilot.official.scoring
import sys, numpy as np
from copilot.tracker.tracker import two_event_scan
from copilot.detect.tip_event import TipEventDetector, TAU
entry=int(sys.argv[1]); starts=[int(v) for v in sys.argv[2:]]
s = two_event_scan(entry); T,R = s["trace"], s["retrace"]; h=s["header"]
for st in starts:
    d = TipEventDetector({"pixel_size_nm": h.pixel_size_nm, "n_columns": h.n_px})
    ps=[d.step(y-st, T[y], R[y])[0] for y in range(st, 1024)]
    ps=np.array(ps); first = np.flatnonzero(ps>=TAU)
    print("start",st,"first alarm", st+first[0] if first.size else None, "p every 25:", " ".join(f"{st+i}:{ps[i]:.2f}" for i in range(100, len(ps), 25)))
