import json, time, numpy as np
exec(open('local_runner.py').read())
from ase.calculators.tersoff import Tersoff
from scipy.optimize import curve_fit
def morse(r, D, al, r0, E0): return D * (1 - np.exp(-al * (r - r0))) ** 2 + E0
out = {}
for name, f in [('Tersoff 1989', 'SiC.tersoff'), ('Erhart-Albe 2005', 'SiC.erhart-albe.tersoff')]:
    t0 = time.time(); calc = Tersoff.from_lammps(f)
    a = best_a(calc); a_cc = a / np.sqrt(3); r = dict(a_lattice_A=a, CC_bond_A=a_cc)
    for site, maker in [('3-fold', make_si3), ('4-fold', make_si4)]:
        at, si = maker(a, calc); relax(at, fmax=0.02, steps=600); m = metrics(at, si, a_cc); r[site] = m
        at.write(f'g22_{name.split()[0]}_{site}.xyz')
    # U(r) for Si-C and far C-C on the 3-fold structure
    at, si = make_si3(a, calc); relax(at, fmax=0.02, steps=600)
    i, j, d = neighbor_list('ijd', at, 2.2); c1 = int(j[(i == si)][0]); r0 = at.get_distance(si, c1, mic=True)
    rs = r0 + np.linspace(-0.25, 0.6, 10); E = scan(at, si, c1, rs, calc)
    fit = {}
    try: p, _ = curve_fit(morse, rs, E, p0=[5, 2, rs[np.argmin(E)], 0], maxfev=20000); fit['Si-C'] = dict(D_eV=p[0], alpha=p[1], r0_A=p[2], k_eV_A2=2 * p[0] * p[1] ** 2)
    except Exception as e: fit['Si-C'] = str(e)
    r['U_SiC'] = dict(r=rs.tolist(), E=E.tolist()); r['morse'] = fit
    out[name] = r; print(name, f'{time.time()-t0:.0f}s', {s: {k: round(v, 3) for k, v in r[s].items() if k != 'profile'} for s in ('3-fold', '4-fold')}, fit, flush=True)
json.dump(out, open('tersoff_results.json', 'w'), indent=1, default=float)
