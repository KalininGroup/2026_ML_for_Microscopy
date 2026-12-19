import pickle, importlib.util
import numpy as np
from scipy import ndimage as ndi
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk3', 'results/factory_runs/1218-024614_find_particles_X2/loop2/find_particles/try3/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = pickle.load(open(LAB + 'seed273.pkl', 'rb'))
img = np.asarray(D['tiles'][0][1], dtype=np.float64); px = D['px']
dets = mod._detect(img, px)
for (r0, c0) in [(48, 928), (230, 295), (85, 632), (360, 595), (780, 205)]:
    print('target', r0, c0)
    for d in dets:
        if abs(d[0] - r0) < 40 and abs(d[1] - c0) < 40:
            print('   det at (%.0f,%.0f) dA %.1f L %.1f W %.1f dark %.1f -> classify %s' % (d[0], d[1], d[2], d[3], d[4], d[5], mod._classify(*d[2:])))
# internal look at first target
pxn = px * 1e9; sc = mod.PX_REF_NM / pxn
s = ndi.gaussian_filter(img, 1.0 * sc); r = s - ndi.gaussian_filter(s, 12.0 * sc)
sig = 1.4826 * np.median(np.abs(r - np.median(r)))
dev = ndi.gaussian_filter(np.abs(r), 1.0 * sc)
edge = dev > 3 * sig
for (r0, c0) in [(48, 928), (230, 295)]:
    sl = (slice(r0 - 14, r0 + 15), slice(c0 - 14, c0 + 15))
    print('edge mask around', r0, c0)
    for row in edge[sl]:
        print(''.join('#' if v else '.' for v in row))
