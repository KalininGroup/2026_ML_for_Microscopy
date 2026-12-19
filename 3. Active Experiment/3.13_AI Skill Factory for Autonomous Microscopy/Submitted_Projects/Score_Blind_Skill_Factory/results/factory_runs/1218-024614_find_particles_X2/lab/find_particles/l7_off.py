"""Loop7: offline replay of _analyse on stored raster tiles (development only; ground truth used only to score).
usage: l7_off.py <skill.py> <pickle name> [step_nm]"""
import sys, pickle, math, time, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skl7', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = pickle.load(open(LAB + sys.argv[2], 'rb'))
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in D['tiles']]
px = D['px']; x0, y0 = D['x0y0']
step = float(sys.argv[3]) if len(sys.argv) > 3 else 2104.5491425279997
p = D['params']
t0 = time.time()
import inspect
if 'step_nm' in inspect.signature(mod._analyse).parameters:
    res = mod._analyse(tiles, px, 1024, x0, y0, p['size_nm'], p['aspect'], step, True)
else:
    res = mod._analyse(tiles, px, 1024, x0, y0, p['size_nm'], p['aspect'], True)
dt = time.time() - t0
keys = ['n_tiles_linked', 'links', 'links_dropped', 'links_candidates_found', 'axis_vote_ncc_sum', 'link_residual_px_max',
        'axis_steps', 'axis_steps_seen', 'axis_source', 'rotation_deg', 'box_coverage', 'returned_total', 'error']
print(sys.argv[2], '(%.1fs)' % dt, {k: res.get(k) for k in keys})
if res.get('positions_nm'):
    ps = D['truth']; found = res['positions_nm']
    lo, hi = p['size_nm']; al, ah = p['aspect']
    wanted = [q for q in ps if lo <= q['d'] <= hi and al <= q['a'] <= ah]
    used = set(); tp = 0
    for fx, fy in found:
        for i, q in enumerate(wanted):
            if i not in used and math.hypot(q['x'] - fx, q['y'] - fy) <= 0.5 * q['d'] + 5:
                used.add(i); tp += 1; break
    pr = tp / len(found) if found else 0; rc = tp / len(wanted) if wanted else 1
    print('   true %d found %d matched %d F1 %.4f' % (len(wanted), len(found), tp, 2 * pr * rc / (pr + rc + 1e-12)))
