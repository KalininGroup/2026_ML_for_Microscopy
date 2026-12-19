import time, numpy as np
from envsem import *
from mlm3.sem import open_session, grab, last_truth
from mlm3.sem.score import score_s1, S1_TASKS
t0=time.time()
s = open_session("S1-a", 3, prefer="harness"); twin = s.twin
print("open", time.time()-t0, s.backend, s.clock_s)
print("WD", twin.Get("AP_WD",0), "kV", twin.Get("AP_ACTUALKV",0), "ap", twin.Get("DP_APERTURE",0), "I", twin.Get("AP_IPROBE",0))
for ap in (0,1,2,3):
    lo, hi = twin.TwinColumn({"aperture": ap})["current_range_A"]
    for I in np.geomspace(max(lo,1e-12), hi, 6):
        c = twin.TwinColumn({"aperture": ap, "current_A": float(I)})
        print("ap %d %5.0fum cond %6.2f I %.4g nA d50 %.3f nm alpha %.2f mrad" % (ap, c["aperture_um"], c["condenser"], c["current_A"]*1e9, c["d50_nm"], c.get("alpha_mrad", np.nan)))
print(twin.TwinColumn({"aperture":0}).keys())
for store in ["512 * 384","256 * 192","1024 * 768"]:
    for r in (0,3,6,9):
        twin.Set("DP_IMAGE_STORE", store); twin.Execute(f"CMD_SCANRATE{r}"); c0=s.clock_s; t=time.time(); im=grab(twin)
        print(store, r, "frame ms", twin.Get("AP_FRAME_TIME",0)[1], "clock dt", round(s.clock_s-c0,3), "wall", round(time.time()-t,2), im.shape, im.dtype, im.mean())
