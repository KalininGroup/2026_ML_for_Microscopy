"""How much does the mixture of two of segment.py depend on the 30,000 random pixels it is fitted on? Same features, scaling and settings (smoothed version), 12 other draws per map.
Run calibrate.py and extract.py first. Usage: python mixture_spread.py [MAP ...]   (about 1 minute per map, prints only; our output: results/mixture_spread.txt)"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'forcelib'))
from fio import OUT
from scipy.ndimage import median_filter
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.mixture import GaussianMixture


def matrix(F):
    A = []
    for k in ('slope', 'adh0', 'peak0', 'diss_cal', 'phi_h'):
        v = F[k].astype(float).copy(); v[~np.isfinite(v)] = np.nanmedian(v); v = median_filter(v.reshape(512, 512), 3).ravel()
        A.append(np.arcsinh((v - np.median(v)) / (np.subtract(*np.percentile(v, [75, 25])) + 1e-9)))
    return np.stack(A, 1)

def otsu(v, nb=256):
    h, e = np.histogram(v, nb); c = (e[1:] + e[:-1]) / 2; w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1); return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]

for fi in [int(a) for a in sys.argv[1:]] or range(7):
    Ff, Fb = [dict(np.load('%s/feat_%d_%d.npz' % (OUT, fi, s))) for s in (0, 1)]; A, B = matrix(Ff), matrix(Fb); mu, sd = A.mean(0), A.std(0); Z, Zb = (A - mu) / sd, (B - mu) / sd
    sl = median_filter(Ff['slope'], 3).ravel(); stiff = sl > otsu(sl[np.isfinite(sl)]); R = []
    for s in range(12):
        g = GaussianMixture(2, n_init=2, random_state=s, max_iter=200).fit(Z[np.random.default_rng(s).choice(len(Z), 30000, replace=False)]); a = g.predict(Z); R.append((ARI(a, g.predict(Zb)), ARI(a, stiff)))
    R = np.array(R); show = lambda v: ' '.join('%.2f' % q for q in np.sort(v))
    print('map %d  forward-backward ARI, 12 draws: %s\n       against the slope threshold:    %s' % (fi, show(R[:, 0]), show(R[:, 1])), flush=True)
