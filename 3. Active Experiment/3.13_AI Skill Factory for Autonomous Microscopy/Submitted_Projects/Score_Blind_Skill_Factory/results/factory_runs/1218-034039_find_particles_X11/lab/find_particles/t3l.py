import numpy as np, importlib.util, warnings
warnings.filterwarnings("ignore")
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
L = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try3/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
z = np.load(L + 't3d_seed2.npz', allow_pickle=True)
offs = sorted(int(v) for v in z['offs'])
lev = []
for off in offs:
    a = z['img_%d' % off].astype(float)
    b = a.reshape(512, 2, 512, 2).mean(axis=(1, 3))
    lev.append(sk._contrast_level(b))
print(offs, np.round(lev, 4))
# emulate the 5-point scan relative to the start with the available points (-2000,-800,0,800,2000)
pts = [-2000, -800, 0, 800, 2000]
x = np.array(pts, float); y = np.array([lev[offs.index(p)] for p in pts]) ** 2
c2, c1, c0 = np.polyfit(x, y, 2)
print('vertex (rel start)', -c1 / (2 * c2), 'truth defocus there = %.0f' % (-555.6 - c1 / (2 * c2)), 'c2>0', c2 > 0, 'ratio', y.max() / y.min())
