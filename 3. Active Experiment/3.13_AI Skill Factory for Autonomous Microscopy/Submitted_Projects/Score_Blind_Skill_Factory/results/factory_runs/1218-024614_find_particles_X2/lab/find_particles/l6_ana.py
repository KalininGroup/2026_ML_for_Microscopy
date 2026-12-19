"""Loop6/try2: split misses / false positives of a stored run against ground truth (development only).
usage: l6_ana.py <skill.py> <pkl name without .pkl> [override K=V,...]"""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = pickle.load(open(LAB + sys.argv[2] + '.pkl', 'rb'))
if len(sys.argv) > 3:
    for kv in sys.argv[3].split(','):
        k, v = kv.split('='); setattr(mod, k, float(v))
tr = D['truth']; par = D['params']
tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
x0, y0 = D['x0y0']
res = mod._analyse(tiles, D['px'], 1024, x0, y0, par['size_nm'], par['aspect'], True)
det = np.array(res['detections'])            # x,y,eqd,a,de,e_lo,e_hi,a_lo,a_hi,dA,L,W,dark,t,ring,area
lo, hi = par['size_nm']; alo, ahi = par['aspect']
want = [p for p in tr if lo <= p['d'] <= hi and alo <= p['a'] <= ahi and abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000]
pos = np.array(res['positions_nm'])
print('t_nm %.2f candidates %d returned %d wanted %d' % (res['edge_doublet_nm'], len(det), len(pos), len(want)))
# misses
cat = {'no_cand': [], 'cand_rejected': [], 'matched': []}
used = set()
for p in want:
    tol = 0.5 * p['d'] + 5
    dd = np.hypot(det[:, 0] - p['x'], det[:, 1] - p['y'])
    near = np.where(dd <= tol)[0]
    # returned?
    ret = False
    if len(pos):
        dp = np.hypot(pos[:, 0] - p['x'], pos[:, 1] - p['y'])
        ret = bool((dp <= tol).any())
    if ret:
        cat['matched'].append(p)
    elif len(near) == 0:
        # look a bit further (position error)
        far = np.where(dd <= 3 * tol)[0]
        p['far'] = len(far)
        cat['no_cand'].append(p)
    else:
        j = near[np.argmin(dd[near])]
        p['est'] = (det[j, 2], det[j, 3], det[j, 5], det[j, 6], det[j, 7], det[j, 8], det[j, 9], det[j, 14])
        cat['cand_rejected'].append(p)
for k, v in cat.items():
    print(k, len(v))
print('-- no candidate: true d histogram [40-50,50-60,60-80,80-120]', np.histogram([p['d'] for p in cat['no_cand']], [40, 50, 60, 80, 121])[0],
      ' matched:', np.histogram([p['d'] for p in cat['matched']], [40, 50, 60, 80, 121])[0],
      ' rejected:', np.histogram([p['d'] for p in cat['cand_rejected']], [40, 50, 60, 80, 121])[0])
print('-- no candidate, shape counts:', {s: sum(1 for p in cat['no_cand'] if p['shape'] == s) for s in set(p['shape'] for p in tr)}, ' of all wanted by shape', {s: sum(1 for p in want if p['shape'] == s) for s in set(p['shape'] for p in tr)})
print('-- no cand with a candidate within 3 tol:', sum(1 for p in cat['no_cand'] if p['far'] > 0))
rej = cat['cand_rejected']
if rej:
    r = np.array([[p['d'], p['a'], *p['est']] for p in rej])
    print('-- rejected: true d med %.1f, est eqd med %.1f (ratio med %.2f), est aspect med %.2f, dA med %.1f, ring frac med %.2f' % (
        np.median(r[:, 0]), np.median(r[:, 2]), np.median(r[:, 2] / r[:, 0]), np.median(r[:, 3]), np.median(r[:, 8]), np.median(r[:, 9])))
    for p in rej[:12]:
        print('   true d %.0f a %.2f %s -> est eqd %.0f [%.0f,%.0f] asp %.2f [%.2f,%.2f] dA %.0f ring %.2f' % (p['d'], p['a'], p['shape'], *p['est'][:6], p['est'][6], p['est'][7]))
# ratio est/true for matched
mm = []
for p in cat['matched']:
    dd = np.hypot(det[:, 0] - p['x'], det[:, 1] - p['y'])
    j = np.argmin(dd)
    mm.append((p['d'], det[j, 2], det[j, 3], p['a']))
mm = np.array(mm)
print('-- matched: est/true eqd median %.2f p10 %.2f p90 %.2f' % (np.median(mm[:, 1] / mm[:, 0]), *np.percentile(mm[:, 1] / mm[:, 0], [10, 90])))
# false positives
fp = []
for q in pos:
    ok = False
    for p in want:
        if math.hypot(p[('x')] - q[0], p['y'] - q[1]) <= 0.5 * p['d'] + 5:
            ok = True; break
    if not ok:
        # nearest true particle of any kind
        dd = np.array([math.hypot(p['x'] - q[0], p['y'] - q[1]) for p in tr])
        j = int(np.argmin(dd)); p = tr[j]
        fp.append((dd[j], p['d'], p['a'], p['shape']))
fp = np.array([(a, b, c) for a, b, c, s in fp]) if fp else np.zeros((0, 3))
print('-- false positives', len(fp), ' nearest true particle within its tol:', int((fp[:, 0] <= 0.5 * fp[:, 1] + 5).sum()) if len(fp) else 0)
if len(fp):
    near = fp[:, 0] <= 0.5 * fp[:, 1] + 5
    print('   FP on a real particle (not wanted): n %d, their true d hist [<30,30-40,40-60,60-120,>120]: %s, aspect>1.6: %d' % (
        near.sum(), np.histogram(fp[near, 1], [0, 30, 40, 60, 120, 1e9])[0], int((fp[near, 2] > 1.6).sum())))
    print('   FP not on any particle: %d' % int((~near).sum()))
