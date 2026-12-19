"""3.24 planning on the PUBLIC column model (GeminiColumn = the twin's TwinColumn): current vs in-focus d50, alpha,
and d50 growth with defocus / astigmatism, per aperture at a high tension. No hidden state is read."""
import sys, numpy as np
from mlm3.sem.column import GeminiColumn, CAL, probe_diameters
kv = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
g = GeminiColumn(); lo, hi = g.branch(kv)
print("kV", kv, "branch", lo, hi)
for ap in range(len(CAL["apertures_um"])):
    for hc in (False,):
        for cond in np.linspace(lo, hi, 7):
            p = g.probe(kv, cond, ap, hc, 5.0)
            d = lambda df, a=0.0: probe_diameters(p, df, (a, 0.0))["d50_m"] * 1e9
            print("ap %5.0f um cond %5.2f  I %8.2f pA  alpha %.2f mrad  d50 %.2f nm  @df100nm %.2f  @df300nm %.2f  @A1=100nm %.2f"
                  % (CAL["apertures_um"][ap], cond, p["current_A"] * 1e12, p["alpha"] * 1e3, d(0), d(100e-9), d(300e-9), d(0, 100e-9)))
