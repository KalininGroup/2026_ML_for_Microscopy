import numpy as np, temview_kit as tk
tem=tk.connect()
for corr in (False,True):
    for kV in (80,200,300):
        tem.set(mode="tem",specimen="au",kV=kV,corrector=corr,fov_nm=10)
        o=tem.acquire().meta["optics"]; lam=o["wavelength_A"]; D=o["focal_spread_A"]
        # standard temporal envelope limit: d = sqrt(pi*lam*Delta/2)
        print(corr,kV,"lam %.5f Delta %.1f A  info %.3f  formula %.3f  Cs %s"%(lam,D,o["information_limit_A"],np.sqrt(np.pi*lam*D/2),o.get("Cs_A")))
