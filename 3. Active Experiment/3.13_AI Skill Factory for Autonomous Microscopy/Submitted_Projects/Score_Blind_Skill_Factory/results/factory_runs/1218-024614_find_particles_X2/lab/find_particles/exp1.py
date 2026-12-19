"""Experiment 1: run the try0 skill in debug mode, save tiles + truth, and compare detections with ground truth."""
import sys, importlib.util, pickle, math
import numpy as np
sys.path.insert(0, '.')
from factory.twin import twin, bench

LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk0', 'results/factory_runs/1218-024614_find_particles_X2/loop1/find_particles/try0/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(a) for a in sys.argv[1:]] or [273, 189]
with twin(slot=13) as port:
    for seed in seeds:
        m = sk.connect(port)
        params, truth = sk.prepare(m, 'find_particles', seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth['offset_nm']; cx, cy = truth['centre_nm']
        cx2, cy2 = cx + ox, cy + oy
        ps = sk._particles('MgO_Au_ZnO_powder', cx2 - 3000, cy2 - 3000, cx2 + 3000, cy2 + 3000)
        tr = []
        for p in ps:
            tr.append(dict(x=p['x_nm'] - ox, y=p['y_nm'] - oy, d=p['equivalent_diameter_nm'], a=sk._aspect(p), size=p['size_nm'],
                           shape=p.get('shape'), keys=list(p.keys())))
        pickle.dump(dict(params=params, truth=tr, res={k: v for k, v in res.items() if k != 'tiles'},
                         tiles=res['tiles'], px=res['px'], x0y0=res['x0y0'], offset=(ox, oy)), open(LAB + 'seed%d.pkl' % seed, 'wb'))
        print('seed', seed, params, 'n truth all', len(tr), 'time', res['seconds'])
        print('first truth keys', tr[0]['keys'], tr[0]['size'], tr[0]['shape'])
        det = np.array(res['detections'])  # x, y, eqd, a, de, dA, L, W, dark
        want = [t for t in tr if params['size_nm'][0] <= t['d'] <= params['size_nm'][1] and params['aspect'][0] <= t['a'] <= params['aspect'][1]]
        print('wanted', len(want), 'detections', len(det))
        nd = 0; nm = 0; rows = []
        for t in want:
            dd = np.hypot(det[:, 0] - t['x'], det[:, 1] - t['y'])
            j = int(np.argmin(dd)); tol = 0.5 * t['d'] + 5
            near = dd[j] <= max(tol, 30)
            rows.append((t['d'], t['a'], dd[j], det[j, 2], det[j, 3], near, dd[j] <= tol))
        rows = np.array(rows, float)
        print('wanted with any detection within max(tol,30nm):', int(rows[:, 5].sum()), ' matched by tol:', int(rows[:, 6].sum()))
        # of those that have a detection nearby: is it passing the classifier?
        near = rows[rows[:, 5] > 0]
        inwin = [(params['size_nm'][0] <= r[3] <= params['size_nm'][1] and params['aspect'][0] <= r[4] <= params['aspect'][1]) for r in near]
        print('near ones passing class window:', sum(inwin), 'of', len(near))
        # size/aspect error among near
        print('true d vs measured eqd (median ratio):', np.median(near[:, 3] / near[:, 0]), ' true a vs measured a median ratio', np.median(near[:, 4] / near[:, 1]))
        for lo, hi in [(1, 2), (2, 3), (3, 6), (6, 12), (12, 60)]:
            sel = near[(near[:, 1] >= lo) & (near[:, 1] < hi)]
            if len(sel):
                print(' true aspect %g-%g: n=%d, meas a median %.2f, meas eqd/true d median %.2f' % (lo, hi, len(sel), np.median(sel[:, 4]), np.median(sel[:, 3] / sel[:, 0])))
        print('wanted by true d bins: ')
        for lo, hi in [(0, 10), (10, 15), (15, 20), (20, 30), (30, 60), (60, 200)]:
            sel = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi)]
            if len(sel):
                print('  d %g-%g: n=%d, with detection near %d, matched %d' % (lo, hi, len(sel), sel[:, 5].sum(), sel[:, 6].sum()))
        # candidates passing window and unmatched: what are they truly?
        sys.stdout.flush()
