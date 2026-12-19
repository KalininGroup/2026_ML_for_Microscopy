"""Replay the class window with different mask-edge margins on the saved detections (development only: ground truth
is used to see the direction of the effect and the marginal precision, not to put a number into the skill)."""
import importlib.util, math, pickle
import numpy as np
B = 'results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/'
spec = importlib.util.spec_from_file_location("skill_try2", "results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
PX = 2.93603

for seed in (262, 16):
    d = pickle.load(open(B + 'exp1_seed%d.pkl' % seed, 'rb'))
    par = d['params']; h = d['res']['halo_nm_on_diameter']
    allp = d['allp']
    xs = np.array([p['x_nm'] for p in allp]); ys = np.array([p['y_nm'] for p in allp])
    box = (xs.min(), xs.max(), ys.min(), ys.max())
    import sys
    sys.path.insert(0, 'external/repo')
    from mlm3 import skills as sk
    ps = [p for p in allp if par['size_nm'][0] <= p['equivalent_diameter_nm'] <= par['size_nm'][1]
          and par['aspect'][0] <= sk._aspect(p) <= par['aspect'][1]]
    det = d['det']
    prev = None
    print('seed', seed, par, 'true', len(ps))
    for edge in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        sel = []
        for r in det:
            if not (box[0] <= r[0] <= box[1] and box[2] <= r[1] <= box[3]):
                continue
            e_lo, e_hi, a_lo, a_hi = mod._interval(r[5], r[6], r[7], h, edge * PX)
            if e_hi >= par['size_nm'][0] and e_lo <= par['size_nm'][1] and a_hi >= par['aspect'][0] and a_lo <= par['aspect'][1]:
                sel.append(r)
        used, tp = set(), 0
        for r in sel:
            for i, p in enumerate(ps):
                if i not in used and math.hypot(p['x_nm'] - r[0], p['y_nm'] - r[1]) <= 0.5 * p['equivalent_diameter_nm'] + 5:
                    used.add(i); tp += 1; break
        f1 = 2 * tp / (len(sel) + len(ps))
        mp = ''
        if prev:
            mp = ' marginal P %.2f' % ((tp - prev[1]) / max(len(sel) - prev[0], 1))
        print('  edge %.1f px: found %d matched %d P %.2f R %.2f F1 %.3f%s' % (edge, len(sel), tp, tp / max(len(sel), 1), tp / len(ps), f1, mp))
        prev = (len(sel), tp)
