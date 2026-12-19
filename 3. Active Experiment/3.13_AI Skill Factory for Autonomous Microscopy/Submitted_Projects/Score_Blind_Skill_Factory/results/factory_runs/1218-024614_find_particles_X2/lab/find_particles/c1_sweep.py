"""Sweep acceptance slack (px) and size-model variants on dumped detections (stored seeds 273 / 189, 6 queries each)."""
import sys
import numpy as np
sys.path.insert(0, 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles')
from b1_eval import evaluate

names = ['rod10-30', 'rod20-60', 'rod40-120', 'rnd10-30', 'rnd20-60', 'rnd40-120']
for tk, fc, slack in [(2.0, 1.05, 0.5), (2.0, 1.05, 1.0), (2.0, 1.05, 1.5), (2.0, 1.05, 2.0), (2.0, 1.05, 3.0),
                      (2.0, 1.10, 1.0), (2.0, 1.10, 1.5), (1.5, 1.05, 1.0), (1.5, 1.05, 1.5), (1.5, 1.10, 1.0)]:
    o = evaluate(tk, fc, slack)
    f1 = [v[0] for v in o]
    print('tk %.1f fc %.2f slack %.1f: mean %.3f >=0.6 %2d/12 min %.3f | ' % (tk, fc, slack, np.mean(f1), sum(v >= 0.6 for v in f1), min(f1))
          + ' '.join('%.2f' % v for v in f1[:6]) + ' || ' + ' '.join('%.2f' % v for v in f1[6:]))
