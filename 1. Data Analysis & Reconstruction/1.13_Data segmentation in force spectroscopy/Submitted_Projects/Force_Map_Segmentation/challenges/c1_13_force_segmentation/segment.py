"""1.13: unsupervised segmentation of each map from per-pixel curve features, and how many classes the data support.
Per map: Gaussian mixture with K = 1..8 on 5 curve features; K by BIC, by stability (two halves of the pixels), by silhouette;
agreement of the classes between the forward and the backward scan; and, for K = 2 and 3, WHAT the classes are: share of the pixels,
median slope and adhesion of each class, and agreement of the K = 2 classes with a plain threshold on the slope (stiff / soft).
No trend removal: subtracting column and row medians is wrong when a stiff area fills most of a column (it removes the contrast).
Writes seg_labels.npz (class maps of the 3x3-smoothed version) for figure.py."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'forcelib'))
from fio import *
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI, silhouette_score
from scipy.ndimage import median_filter, uniform_filter, sobel
t0 = time.time(); rng = np.random.default_rng(0)
# feature sets, all from the force curve. 'new' (default): in-contact slope on the calibrated axis, adhesion and peak force with a baseline linear in the
# height, closed-loop dissipation on the calibrated axis, phase of the in-contact deflection against the free wave.
# 'old' (first version, kept to reproduce it): loading slope, adhesion, peak force, dissipation, contact time, on the raw height axis. FEATSET=old|new.
FEATSET = os.environ.get('FEATSET', 'new')
FEATS = {'old': ['rho', 'adh', 'peak', 'diss', 'tcont'], 'new': ['slope', 'adh0', 'peak0', 'diss_cal', 'phi_h']}[FEATSET]
KS = list(range(1, 9)); NFIT = 30000
FI = files(); names = [short(f) for f in FI]; KSPRING = [e['k'] for e in json.load(open(OUT + '/calib.json'))['estimates']]

def load(fi, seg):
    z = np.load(OUT + '/feat_%d_%d.npz' % (fi, seg)); return {k: z[k] for k in z.files}
def matrix(F, smooth):
    A = []
    for k in FEATS:
        v = F[k].astype(np.float64).copy(); v[~np.isfinite(v)] = np.nanmedian(v)
        if smooth: v = median_filter(v.reshape(512, 512), 3).ravel()
        s = np.subtract(*np.percentile(v, [75, 25])) + 1e-9; v = np.arcsinh((v - np.median(v)) / s)   # tames the long tails
        A.append(v.ravel())
    return np.stack(A, 1)
def standardize(A, ref=None):
    mu, sd = (A.mean(0), A.std(0)) if ref is None else ref; return (A - mu) / sd, (mu, sd)
def coherence(lab):
    l = lab.reshape(512, 512); same = (l[:, 1:] == l[:, :-1]).mean(); r = rng.permutation(l.ravel()).reshape(512, 512); return same, (r[:, 1:] == r[:, :-1]).mean()
def otsu(v, nb=256):
    h, e = np.histogram(v, nb); c = (e[1:] + e[:-1]) / 2; w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1); return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]

summary = {}; keep = {}
VARIANTS = (True,) if 'smooth' in sys.argv[1:] else (False, True)      # `python segment.py smooth`: only the 3x3-smoothed version
for smooth in VARIANTS:
    rng = np.random.default_rng(0)      # same random draws for each version, whichever versions are run
    print('\n######## features %s' % ('3x3 median-smoothed' if smooth else 'single pixel'), flush=True)
    for fi in range(7):
        Ff, Fb = load(fi, 0), load(fi, 1)
        Af = matrix(Ff, smooth); Z, st = standardize(Af); Ab = matrix(Fb, smooth); Zb, _ = standardize(Ab, st)
        sub = rng.choice(len(Z), NFIT, replace=False)
        bic = {}; gm = {}
        for K in KS:
            g = GaussianMixture(K, covariance_type='full', n_init=2, random_state=0, max_iter=200).fit(Z[sub]); bic[K] = g.bic(Z[sub]); gm[K] = g
        # stability: two independent halves of the pixels -> labels on all pixels -> ARI
        stab = {}
        for K in KS[1:]:
            a = []
            for r in range(4):
                p = rng.permutation(len(Z)); i1, i2 = p[:NFIT // 2], p[NFIT // 2:NFIT]
                l1 = GaussianMixture(K, n_init=1, random_state=r).fit(Z[i1]).predict(Z[::7]); l2 = GaussianMixture(K, n_init=1, random_state=100 + r).fit(Z[i2]).predict(Z[::7]); a.append(ARI(l1, l2))
            stab[K] = float(np.mean(a))
        # forward -> backward agreement: model fitted on the forward scan applied to the backward scan (different curves, same sample)
        lab = {K: gm[K].predict(Z) for K in KS[1:]}; fb = {K: ARI(lab[K], gm[K].predict(Zb)) for K in KS[1:]}
        km = {K: silhouette_score(Z[sub[:4000]], KMeans(K, n_init=3, random_state=0).fit_predict(Z[sub[:4000]])) for K in KS[1:]}
        Kbic = min(bic, key=bic.get); Kstab = max([K for K in KS[1:] if stab[K] >= 0.8] or [1]); Ksil = max(km, key=km.get)
        # simple baseline: Otsu threshold on the slope alone (2 classes)
        v = Af[:, 0]; th = otsu(v); lo = (v > th).astype(int); lo_b = (Ab[:, 0] > th).astype(int)
        coh2 = coherence(lab[2]); cohO = coherence(lo)
        print('file %d %s: K by BIC %d | by stability(ARI>=0.8) %d | by silhouette %d' % (fi, names[fi], Kbic, Kstab, Ksil))
        print('   BIC drop vs K  :', {K: round(bic[K] - bic[1]) for K in KS[1:]})
        print('   stability ARI  :', {K: round(stab[K], 2) for K in KS[1:]})
        print('   fwd->bwd ARI   :', {K: round(fb[K], 2) for K in KS[1:]})
        print('   silhouette     :', {K: round(km[K], 2) for K in KS[1:]})
        print('   baseline Otsu(' + FEATS[0] + '): fwd/bwd ARI %.2f, neighbour agreement %.2f (random %.2f); GMM K=2: fwd/bwd ARI %.2f, neighbour agreement %.2f (random %.2f)' % (ARI(lo, lo_b), *cohO, fb[2], *coh2))
        if FEATSET == 'new':
            # what the classes are. Reference: stiff / soft by Otsu threshold on the 3x3-smoothed calibrated slope itself (as compare_calib.py)
            sl = median_filter(Ff['slope'], 3).ravel(); stiff = sl > otsu(sl[np.isfinite(sl)]); adh = Ff['adh0'].ravel() * KSPRING[fi]
            topo = Ff['topo']; grad = np.hypot(sobel(uniform_filter(topo, 3), 0), sobel(uniform_filter(topo, 3), 1)).ravel()
            for K in (2, 3):
                print('   K=%d classes (share %%, median slope, median adhesion nN, relative topography gradient, share of the class that is stiff by the slope threshold):' % K,
                      [(round(100 * float((lab[K] == c).mean()), 1), round(float(np.nanmedian(sl[lab[K] == c])), 2), round(float(np.median(adh[lab[K] == c])), 1), round(float(grad[lab[K] == c].mean() / grad.mean()), 2), round(float(stiff[lab[K] == c].mean()), 2)) for c in range(K)])
            c_st = int(np.argmax([np.nanmedian(sl[lab[2] == c]) for c in range(2)])); g_st = lab[2] == c_st
            print('   K=2 against the slope threshold: ARI %.2f, same class in %.1f %% of the pixels; of the stiff pixels (%.1f %% of the map) %.0f %% are in the stiffer class; of the soft pixels %.0f %% are in the softer class'
                  % (ARI(g_st, stiff), 100 * (g_st == stiff).mean(), 100 * stiff.mean(), 100 * g_st[stiff].mean(), 100 * (~g_st)[~stiff].mean()))
            # does any K give a class that IS the stiff phase? best class per K: purity (share of the class that is stiff) and recall (share of the stiff pixels in it)
            best = {}
            for K in KS[1:]:
                pr = [(float(stiff[lab[K] == c].mean()), float((lab[K] == c)[stiff].mean())) for c in range(K) if (lab[K] == c).any()]; best[K] = max(pr, key=lambda q: 2 * q[0] * q[1] / (q[0] + q[1] + 1e-9))
            print('   class closest to the stiff phase, per K (purity, recall):', {K: (round(v[0], 2), round(v[1], 2)) for K, v in best.items()})
            if smooth: keep['k2_%d' % fi] = g_st.reshape(512, 512); keep['k3_%d' % fi] = lab[3].reshape(512, 512).astype(np.int8); keep['otsu_%d' % fi] = stiff.reshape(512, 512)
        summary[(smooth, fi)] = dict(Kbic=Kbic, Kstab=Kstab, Ksil=Ksil)
print('feature set', FEATSET, FEATS)
print('\nSUMMARY of K estimates (BIC / stability / silhouette):')
for key in VARIANTS: print('  3x3-smoothed' if key else '  single pixel', [(summary[(key, f)]['Kbic'], summary[(key, f)]['Kstab'], summary[(key, f)]['Ksil']) for f in range(7)])
if keep: np.savez_compressed(OUT + '/seg_labels.npz', **keep)
print('total', round(time.time() - t0))
