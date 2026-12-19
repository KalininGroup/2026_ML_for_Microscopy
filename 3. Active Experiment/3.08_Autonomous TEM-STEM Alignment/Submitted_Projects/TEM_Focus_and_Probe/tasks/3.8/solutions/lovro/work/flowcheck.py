import numpy as np
from dev_ronch import *
from scipy.optimize import fsolve
m = tk.connect(); m.set(kV=200); m.challenge("corrector-ronch", seed=101)
ptrue = mis_to_p(m.reveal()["hidden"]["mis"])
knob = -ptrue.copy(); knob[0] += 30  # nearly aligned, residual C1 = 3 nm only
for D, d in [(0, 20), (500, 20), (500, 100), (1500, 50)]:
    a = np.zeros(10); a[0] = D; b = a.copy(); b[0] += d
    Ia, Ib = acquire(m, knob + a), acquire(m, knob + b)
    for meth, rad in [("ilk", 7), ("ilk", 12), ("tvl1", 0)]:
        v, u = flow(Ia, Ib, meth, rad)
        # predicted: true total C1 at a is ta = 30 + D (Å); b: ta + d.  feature: (ta)θ = (ta+d)(θ+Δ) -> Δ = -d θ/(ta+d)
        ta = 30 + D
        pu = -d * TX / (ta + d) / PIX; pv = -d * TY / (ta + d) / PIX
        r = np.hypot(TX, TY); msk = (r > 0.01) & (r < 0.04)
        ratio = np.median((u * TX + v * TY)[msk] / (pu * TX + pv * TY)[msk])
        print(f"D={D} d={d} {meth}{rad}: median measured/predicted radial flow = {ratio:.3f}; typical pred px at 30mrad = {d*0.03/(ta+d)/PIX:.2f}")
