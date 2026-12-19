import numpy as np, json
from abtem.parametrizations import LobatoParametrization, KirklandParametrization
lob = LobatoParametrization()
def f_twin(Z, s): return (0.3*Z**0.8*np.exp(-3.5*s*s) + 0.0239*Z/(s*s+1))*np.exp(-0.4*s*s)
s = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5])
out = {}
for sym, Z in [("C",6),("O",8),("Si",14),("Ti",22),("Sr",38),("Au",79)]:
    fe = lob.scattering_factor(sym)
    # abTEM's scattering factors take k = 2s (1/Å); check units with a known value
    ref = np.array([float(fe(np.array([(2*x)**2]))[0]) for x in s])  # Lobato: argument is g^2, g = 1/d = 2s
    tw = f_twin(Z, s)
    out[sym] = dict(ref=ref.round(3).tolist(), twin=tw.round(3).tolist(), ratio=(tw/ref).round(2).tolist())
    print(sym, "s:", s.tolist()); print("   Lobato :", ref.round(3)); print("   twin   :", tw.round(3)); print("   ratio  :", (tw/ref).round(2))
json.dump(out, open("fe_check.json","w"), indent=1)
