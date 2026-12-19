import numpy as np, math
from envsem import *
from mlm3.sem import open_session, grab, last_truth
from mlm3.sem.score import score_s1, S1_TASKS
from mlm3.sem.microscope import probe_diameters
for task in []:
    for seed in [1,2,3]:
        s = open_session(task, seed, prefer="harness"); m = s.sem; tw = s.twin
        p = m._probe(); ast = m._astig_m()
        wdf = m.wd_focus_mm(); surf = m.stage_wd_mm()
        print(task, seed, "kV", m.eht_kv, "ap", m.aperture, "cond %.2f" % m.cond, "I %.3g" % p["current_A"], "alpha %.2f mrad" % (p["alpha"]*1e3),
              "focus-surf %.2f um" % ((wdf-surf)*1e3), "WDoffset %.2f um" % (m._focus_offset_mm*1e3), "astig A1 um", np.round(np.array(ast)*1e6,3),
              "d50 now %.2f nm" % (probe_diameters(p, (wdf-surf)*1e-3, ast)["d50_m"]*1e9), "d50 inf %.2f" % (probe_diameters(p, 0, (0,0))["d50_m"]*1e9))
# detector CNR per incident electron
s = open_session("S1-a", 1, prefer="harness"); m = s.sem; tw = s.twin
m._focus_offset_mm = 0.0
m.set_wd(m.stage_wd_mm()); m._astig_um = np.zeros(2); 
tw.Set("DP_IMAGE_STORE","512 * 384"); tw.Set("AP_MAG", 1003.4e-3/(512*0.8e-9)); 
for det in ["InLens","SE2","aBSD"]:
    tw.Set("DP_DETECTOR_TYPE", det); tw.Execute("CMD_SCANRATE3"); grab(tw)
    L = last_truth(tw, ("material","clean")); names=list(L.get("materials",[])); mat=np.asarray(L["material"]); clean=np.asarray(L["clean"],float)
    print(names); g = names.index("Au") if "Au" in names else 2; c = names.index("C") if "C" in names else 0; n_inc = m.probe_current()*m.scan_info()["dwell_s"]/1.602e-19
    au, cc = clean[mat==g], clean[mat==c]
    print(det, names, "n_inc %.1f" % n_inc, "Au %.3f C %.3f" % (au.mean(), cc.mean()), "CNR %.2f" % ((au.mean()-cc.mean())/math.sqrt(cc.mean())), "CNR per sqrt(n_inc) %.4f" % ((au.mean()-cc.mean())/math.sqrt(cc.mean())/math.sqrt(n_inc)), "frac Au %.3f" % (mat==g).mean())
print(score_s1(s))
