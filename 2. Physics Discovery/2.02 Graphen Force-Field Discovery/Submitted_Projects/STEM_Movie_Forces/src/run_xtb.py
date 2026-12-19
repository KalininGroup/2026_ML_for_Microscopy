import json, sys, time, numpy as np
exec(open('local_runner.py').read())
N = 8
from tblite.ase import TBLite
from ase.io import write, read
calc = TBLite(method='GFN2-xTB', verbosity=0)
site = sys.argv[1]; t0 = time.time()
a = float(json.load(open('xtb_a.json'))['a']) if site != 'lattice' else None
if site == 'lattice':
    A = np.linspace(2.44, 2.48, 5); E = []
    for x in A: at = pristine(x, calc); E.append(at.get_potential_energy())
    c = np.polyfit(A, E, 2); a = float(-c[1] / (2 * c[0])); json.dump(dict(a=a), open('xtb_a.json', 'w')); print('a', a, f'{time.time()-t0:.0f}s')
else:
    at, si = (make_si3 if site == '3-fold' else make_si4)(a, calc)
    FIRE(at, logfile='xtb_%s.log' % site).run(fmax=0.03, steps=170)
    m = metrics(at, si, a / np.sqrt(3)); write(f'g22_xtb_{site}.xyz', at)
    r = json.load(open('xtb_results.json')) if __import__('os').path.exists('xtb_results.json') else {}
    r[site] = m; r['a_lattice_A'] = a; json.dump(r, open('xtb_results.json', 'w'), indent=1, default=float)
    print(site, f'{time.time()-t0:.0f}s', {k: round(v, 3) for k, v in m.items() if k != 'profile'})
