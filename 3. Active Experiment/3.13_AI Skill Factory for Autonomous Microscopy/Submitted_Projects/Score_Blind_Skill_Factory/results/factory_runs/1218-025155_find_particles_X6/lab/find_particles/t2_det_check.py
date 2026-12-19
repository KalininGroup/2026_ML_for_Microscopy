import importlib.util
import time

import numpy as np

B = 'results/factory_runs/1218-025155_find_particles_X6/'
spec = importlib.util.spec_from_file_location('sk2', B + 'loop3/find_particles/try2/skill.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
big = np.load(B + 'lab/find_particles/l3_big291.npy').astype(float)
print(big.shape, np.median(big))
px = 1.9798
t = time.time()
dets, sig = mod._detect_multi(big, px, [40.0, 120.0])
print('time %.1f s' % (time.time() - t), 'n', len(dets), 'sig', sig)
from collections import Counter
print(Counter(d['scale'] for d in dets))
deq = np.array([d['deq'] for d in dets])
print('deq>45:', int((deq > 45).sum()), ' deq>60:', int((deq > 60).sum()), ' deq>90:', int((deq > 90).sum()))
sel = [d for d in dets if d['deq'] + 0.75 * d['sm'] * px >= 40 and d['deq'] - 0.75 * d['sm'] * px <= 120 and d['asp'] <= 2.0 and not d['border']]
print('would pass size/aspect (incl. out of window):', len(sel), Counter(d['scale'] for d in sel))
