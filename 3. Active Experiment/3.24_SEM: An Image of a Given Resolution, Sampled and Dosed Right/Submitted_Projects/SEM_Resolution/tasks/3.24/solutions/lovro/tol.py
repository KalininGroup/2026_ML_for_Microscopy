import numpy as np
from envsem import *
from mlm3.sem import open_session
from mlm3.sem.microscope import probe_diameters, SEMCAL
print("stig um per pct", SEMCAL["stig_um_per_pct"])
for task, tgt in [("S1-a",2),("S1-b",4),("S1-c",10)]:
    s = open_session(task, 1, prefer="harness"); m = s.sem; p = m._probe()
    dz = np.linspace(-3e-6, 3e-6, 601)
    d = np.array([probe_diameters(p, z, (0,0))["d50_m"]*1e9 for z in dz])
    ok = dz[d <= tgt]; print(task, "alpha %.2f" % (p["alpha"]*1e3), "defocus window (no astig) %.0f..%.0f nm" % (ok.min()*1e9, ok.max()*1e9))
    for a in [0.05, 0.1, 0.2, 0.3, 0.5]:
        best = min(probe_diameters(p, z, (a*1e-6, 0))["d50_m"]*1e9 for z in np.linspace(-1e-6,1e-6,201))
        print("   A1 %.2f um -> best d50 %.2f nm" % (a, best))
