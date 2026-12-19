"""1.22 Find It, Measure It (brass): rank 50x50 px tiles for follow-up EDS. Same tiling, eligibility, budget (40),
target (within-tile SD of Zn/(Cu+Zn), EDS withheld from ranking) and lift as scripts/rank22.py, which is re-run here
as the baseline. Three pre-registered rankers, all reported (none selected on the target):
  scale   : composition (BSD sum) smoothed to the EDS sampling scale (from the EDS sidecar: 40 um / 90 px, SEM grid
            27.87 um / 1000 px -> 15.9 SEM px per EDS px), tile SD. Physics prior: rank what EDS can resolve.
  gmm     : 2-phase GMM on [composition, SE] smoothed at the same scale; tile score = mean p(1-p) (phase mixing).
  dino    : frozen DINOv3 ViT-S/16 features of the [SE, composition, SE] image, PCA 8 -> KMeans 2 phases,
            smoothed at EDS scale, tile score = mean p(1-p). No labels, no EDS.
Usage (from data-access-b): .venv/bin/python -I scripts/rank22_p9.py [method ...]"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np, tifffile
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr, rankdata
from bm_common import log_result

p = next(Path('dl_qd/unz').glob('*/data/Brass'))
EDS_PX = (40 / 90) / (27.8688 / 1000)  # SEM px per EDS px (sidecar extents)
SIG = EDS_PX / 2.355  # Gaussian with FWHM of one EDS pixel


def tiles(a):
    return a.reshape(20, 50, 20, 50).transpose(0, 2, 1, 3).reshape(400, -1)


def rd(name):
    return tifffile.imread(p / 'SEM_BSD_AFM' / (name + '.tif')).astype(np.float64)


se, comp = rd('sem_secondary_electron'), rd('composition_processed')
s_base, b_base = tiles(se).std(1), tiles(comp).std(1)
valid = np.flatnonzero(np.isfinite(s_base + b_base))
cu, zn = [np.load(p / 'EDS' / f'eds_{e}_map_on_sem_grid.npy') for e in ('Cu', 'Zn')]
target = tiles(zn / (cu + zn)).std(1)[valid]


def nsmooth(a, s):  # NaN-aware Gaussian
    m = np.isfinite(a); a0 = np.where(m, a, 0)
    return gaussian_filter(a0, s) / np.maximum(gaussian_filter(m.astype(float), s), 1e-6)


def zs(a):
    return (a - np.nanmean(a)) / np.nanstd(a)


def m_baseline():
    return rankdata(s_base[valid]) + rankdata(b_base[valid])


def m_scale():
    return tiles(nsmooth(comp, SIG)).std(1)[valid]


def mixing(prob):
    q = nsmooth(prob, SIG)
    return tiles(q * (1 - q)).mean(1)[valid]


def m_gmm():
    from sklearn.mixture import GaussianMixture
    X = np.stack([zs(nsmooth(comp, SIG)), zs(nsmooth(se, SIG))], -1).reshape(-1, 2)
    ok = np.isfinite(X).all(1)
    g = GaussianMixture(2, random_state=0).fit(X[ok][::7])
    pr = np.full(X.shape[0], np.nan); pr[ok] = g.predict_proba(X[ok])[:, 0]
    return mixing(pr.reshape(comp.shape))


def m_dino():
    import torch, timm, torch.nn.functional as F
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    m = timm.create_model('vit_small_patch16_dinov3.lvd1689m', pretrained=True, num_classes=0, dynamic_img_size=True).eval()
    norm = lambda a: np.clip((a - np.nanpercentile(a, 1)) / (np.nanpercentile(a, 99) - np.nanpercentile(a, 1)), 0, 1)
    c = np.nan_to_num(norm(comp), nan=float(np.nanmedian(norm(comp)))); s = norm(se)
    img = np.stack([s, c, s]).astype(np.float32)
    x = torch.from_numpy(img)[None]; x = F.interpolate(x, size=(1024, 1024), mode='bilinear', align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]; std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    with torch.no_grad():
        t = m.forward_features((x - mean) / std)[:, m.num_prefix_tokens:]
    f = t.reshape(64, 64, -1).numpy()
    z = PCA(8, random_state=0).fit_transform(f.reshape(-1, f.shape[-1]))
    lab = KMeans(2, n_init=10, random_state=0).fit_predict(z).reshape(64, 64).astype(np.float32)
    pr = F.interpolate(torch.from_numpy(lab)[None, None], size=comp.shape, mode='bilinear', align_corners=False)[0, 0].numpy().astype(np.float64)
    pr[~np.isfinite(comp)] = np.nan
    return mixing(pr)


def evaluate(score):
    idx = np.argsort(-score)[:40]
    return spearmanr(score, target).statistic, target[idx].mean() / target.mean(), idx


if __name__ == '__main__' and '--robust' in sys.argv:
    robustness(); sys.exit()
if __name__ == '__main__':
    meths = sys.argv[1:] or ['baseline', 'scale', 'gmm', 'dino']
    sb, lb, _ = evaluate(m_baseline())
    print(f'EDS px = {EDS_PX:.1f} SEM px, sigma {SIG:.2f} | tiles {len(valid)} budget 40')
    ids = {'scale': 'm-P9L-05', 'gmm': 'm-P9L-06', 'dino': 'm-P9L-07'}
    for k in meths:
        t0 = time.time(); sc = globals()['m_' + k](); rt = time.time() - t0
        sp, lift, idx = evaluate(sc)
        print(f'{k:9s} Spearman {sp:.4f} | lift {lift:.4f}x | top5 centers {[(int(i%20*50+25), int(i//20*50+25)) for i in valid[idx[:5]]]} | {rt:.1f}s')
        if k != 'baseline':
            log_result('1.22', ids[k], 'brass tile enrichment lift @40 (Zn-fraction SD, rank22.py target)', lb, lift,
                       f'cd data-access-b && .venv/bin/python -I scripts/rank22_p9.py {k}', 0, rt,
                       {'spearman': round(float(sp), 4), 'spearman_baseline': round(float(sb), 4)})


def robustness():
    """Lift at budgets 20/40/80, plus the oracle ceiling (top-k by the target itself, an upper bound, not a method)
    and 1000 random-ranking draws for the chance spread. Run: rank22_p9.py --robust"""
    sc = {k: globals()['m_' + k]() for k in ['baseline', 'scale', 'gmm']}
    rng = np.random.default_rng(0)
    for B in (20, 40, 80):
        orc = np.sort(target)[::-1][:B].mean() / target.mean()
        rnd = np.array([target[rng.permutation(len(target))[:B]].mean() / target.mean() for _ in range(1000)])
        row = ' | '.join(f'{k} {target[np.argsort(-v)[:B]].mean()/target.mean():.3f}' for k, v in sc.items())
        print(f'budget {B}: {row} | oracle {orc:.3f} | random p95 {np.percentile(rnd, 95):.3f}')
