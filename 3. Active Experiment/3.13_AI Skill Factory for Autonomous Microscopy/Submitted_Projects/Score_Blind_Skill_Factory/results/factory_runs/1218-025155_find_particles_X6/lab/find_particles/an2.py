import importlib.util
import numpy as np
from scipy import ndimage as ndi
from skimage import registration

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SKILL = "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for seed in (12, 1, 22):
    t = np.load(LAB + 'seed%d_tiles.npz' % seed)['tiles'].astype(float)
    ref = t[0]
    fr = mod._flat(ref)
    for i in (1, 2):
        a = t[i]
        fa = mod._flat(a)
        res = {}
        res['raw'] = -registration.phase_cross_correlation(ref, a, upsample_factor=10)[0]
        res['flat'] = -registration.phase_cross_correlation(fr, fa, upsample_factor=10)[0]
        dog = lambda x: ndi.gaussian_filter(x, 1.0) - ndi.gaussian_filter(x, 8.0)
        res['dog'] = -registration.phase_cross_correlation(dog(fr), dog(fa), upsample_factor=10)[0]
        res['dog_nonorm'] = -registration.phase_cross_correlation(dog(fr), dog(fa), upsample_factor=10, normalization=None)[0]
        print(seed, i, {k: np.round(v, 1).tolist() for k, v in res.items()})
        g = res['raw']
        d, q = mod._local_shift(ndi.gaussian_filter(fr, 1.2), ndi.gaussian_filter(fa, 1.2), g, search=50)
        print('   local from raw guess', np.round(d, 2), round(q, 2))
        d, q = mod._local_shift(ndi.gaussian_filter(fr, 1.2), ndi.gaussian_filter(fa, 1.2), g + np.array([20, -25]), search=50)
        print('   local from off guess (+20,-25)', np.round(d, 2), round(q, 2))
