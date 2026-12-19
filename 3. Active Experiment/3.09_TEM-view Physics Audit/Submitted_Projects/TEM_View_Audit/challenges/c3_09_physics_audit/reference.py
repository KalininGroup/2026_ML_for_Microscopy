"""How far are TEM-view's electron scattering factors and extinction distances from tabulated ones? (Lobato & Van Dyck 2014 and Kirkland, parameters as stored in abTEM)
python reference.py PARAMETER_FOLDER"""
import json, sys
import numpy as np
P = sys.argv[1]; L, K = (json.load(open(f"{P}/{n}.json")) for n in ("lobato", "kirkland"))
def lobato(el, s): a, b = np.array(L[el]); g2 = (2 * s) ** 2; return float((a * (2 + b * g2) / (1 + b * g2) ** 2).sum())
def kirkland(el, s): a, b, c, d = np.array(K[el]); g2 = (2 * s) ** 2; return float((a / (g2 + b)).sum() + (c * np.exp(-d * g2)).sum())
def twin(Z, s): return (.3 * Z ** .8 * np.exp(-3.5 * s * s) + .0239 * Z / (s * s + 1))          # js/physics.js fElec, without its Debye-Waller factor exp(-0.4 s^2)
EL = dict(C=6, O=8, Si=14, Ti=22, Sr=38, Au=79)
print("scattering factor (A)        s = 0          0.1           0.2           0.4    [twin / Lobato (Kirkland)]")
for e, Z in EL.items(): print(f"{e:3s}", "   ".join("%.2f / %.2f (%.2f)" % (twin(Z, s), lobato(e, s), kirkland(e, s)) for s in (0, .1, .2, .4)))
fcc = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]); C = dict(Si=(5.431, [("Si", p + d) for d in (0, .25) for p in fcc]), Au=(4.078, [("Au", p) for p in fcc]), SrTiO3=(3.905, [("Sr", [0, 0, 0]), ("Ti", [.5] * 3), ("O", [.5, .5, 0]), ("O", [.5, 0, .5]), ("O", [0, .5, .5])]))
def F(cr, hkl, f): a, B = C[cr]; s = np.linalg.norm(hkl) / 2 / a; return abs(sum(f(e, s) * np.exp(-.4 * s * s) * np.exp(2j * np.pi * np.dot(hkl, p)) for e, p in B))
def lam(kV): V = kV * 1e3; return 12.2643 / np.sqrt(V * (1 + .978476e-6 * V))
print("\nextinction distance (nm) at 200 kV and 100 kV, same Debye-Waller factor: twin, tabulated factors, ratio; last: the twin's own scale 3.7 replaced by pi")
for cr, G in (("Si", ([1, 1, 1], [2, 2, 0], [4, 0, 0], [3, 1, 1])), ("Au", ([1, 1, 1], [2, 0, 0], [2, 2, 0])), ("SrTiO3", ([1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 0, 0]))):
    for g in G:
        ft, fl = F(cr, g, lambda e, s: twin(EL[e], s)), F(cr, g, lobato); V = C[cr][0] ** 3; x = lambda k, f, kV: k * V / lam(kV) / (1 + kV * 1e3 / 510998.95) / f / 10
        print(f"{cr:7s}{''.join(map(str, g))}  F {ft:6.2f} / {fl:6.2f} A   200 kV: {x(3.7, ft, 200):7.1f} / {x(np.pi, fl, 200):6.1f} nm, ratio {x(3.7, ft, 200) / x(np.pi, fl, 200):5.2f}   100 kV: {x(3.7, ft, 100):7.1f} / {x(np.pi, fl, 100):6.1f} nm")
