import numpy as np, importlib.util, warnings
from scipy import ndimage as ndi
warnings.filterwarnings("ignore")
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
L = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try3/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
z = np.load(L + 't3d_seed2.npz', allow_pickle=True)
offs = [int(v) for v in z['offs']]
print('offs', offs)
def binned(a):
    return a.reshape(512, 2, 512, 2).mean(axis=(1, 3))
def metrics(a):
    lit = sk._lit_mask(a)
    r = sk._prep(a)
    out = {}
    for sm in (1.0, 1.5):
        g = ndi.gaussian_filter(r, sm)
        gl = g[lit]
        med = np.median(gl)
        sg = 1.4826 * np.median(np.abs(gl - med))
        ag = np.abs(gl - med)
        n = max(int(0.03 * ag.size), 10)
        top = np.sort(ag)[-n:].mean()
        out['top3_sm%.1f' % sm] = top / 1e-3
        out['frac4s_sm%.1f' % sm] = np.mean(ag > 4 * 0.0015) * 1e3 if False else np.mean(ag > 4 * sg) * 1e3
        out['sg_sm%.1f' % sm] = sg * 1e3
        out['var_sm%.1f' % sm] = np.var(gl) * 1e5
        out['p99_sm%.1f' % sm] = np.percentile(ag, 99) * 1e3
        out['skew_sm%.1f' % sm] = np.mean((gl - med) ** 3) / np.var(gl) ** 1.5
        out['neg_minus_pos_sm%.1f' % sm] = (np.mean(gl < med - 4 * sg) - np.mean(gl > med + 4 * sg)) * 1e3
    return out
rows = {}
for off in offs:
    a = z['img_%d' % off].astype(float)
    for name, aa in (('full', a), ('bin', binned(a))):
        rows[(off, name)] = metrics(aa)
keys = list(rows[(offs[0], 'bin')].keys())
for name in ('bin',):
    print(name)
    for k in keys:
        print('%-22s' % k, ' '.join('%8.2f' % rows[(off, name)][k] for off in sorted(offs)))
print('sorted offs', sorted(offs))
