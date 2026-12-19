"""Scaling and merging of per-frame observations, and half-set evaluation.

Observation model: I_obs = k_f * P * I_hkl + noise, where the excitation factor
P (0..~1) is not modelled per observation; the merged value is a (robust)
mean over frames and therefore proportional to <P> I_hkl."""
import numpy as np
from . import ambiguity as AM


def unique_index(H, laue):
    Hc = AM.laue_canon(H, laue)
    u, first, inv = np.unique(AM.key(Hc), return_index=True, return_inverse=True)
    return Hc[first], inv


def robust_merge(v, w, inv, nu, reject=None):
    """Weighted mean per unique reflection with optional rejection of high outliers
    (contamination by other lattices): values above median + reject * spread, where
    spread is the scaled median absolute deviation, are dropped."""
    keep = np.ones(len(v), bool)
    if reject is not None:
        order = np.lexsort((v, inv))
        vi = v[order]; ii = inv[order]
        starts = np.flatnonzero(np.r_[True, ii[1:] != ii[:-1]]); ends = np.r_[starts[1:], len(vi)]
        med = np.zeros(nu); spread = np.zeros(nu)
        for a, e in zip(starts, ends):
            x = vi[a:e]; m = np.median(x)
            med[ii[a]] = m; spread[ii[a]] = 1.4826 * np.median(np.abs(x - m))
        gs = np.median(spread[spread > 0]) if (spread > 0).any() else 1.0
        keep = v <= med[inv] + reject * np.maximum(spread[inv], gs)
    sw = np.bincount(inv[keep], w[keep], nu)
    m = np.bincount(inv[keep], (w * v)[keep], nu) / np.maximum(sw, 1e-30)
    n = np.bincount(inv[keep], minlength=nu)
    d = v - m[inv]
    var = np.bincount(inv[keep], (w * d * d)[keep], nu) / np.maximum(sw, 1e-30)
    sem = np.sqrt(var / np.maximum(n - 1, 1))
    return m, sem, n, keep


def frame_scales(fidx, I, sig, inv, nframes, mode='sumdet', ref=None, kmin=0.05):
    used = np.bincount(fidx, minlength=nframes) > 0
    if mode == 'none':
        k = np.ones(nframes)
    elif mode == 'sumdet':
        det = I / sig > 4
        k = np.bincount(fidx[det], I[det], nframes)
    elif mode == 'ref':
        strong = ref[inv] > np.quantile(ref, 0.6)
        num = np.bincount(fidx[strong], (I * ref[inv])[strong], nframes)
        den = np.bincount(fidx[strong], (ref[inv] ** 2)[strong], nframes)
        k = num / np.maximum(den, 1e-30)
    elif mode in ('logratio', 'medratio', 'sumratio'):
        r = ref[inv]
        strong = (r > np.quantile(ref, 0.5))
        k = np.zeros(nframes)
        if mode == 'sumratio':
            k = np.bincount(fidx[strong], I[strong], nframes) / np.maximum(np.bincount(fidx[strong], r[strong], nframes), 1e-30)
        else:
            sel = strong & (I / sig > 4) if mode == 'logratio' else strong
            order = np.argsort(fidx[sel], kind='stable'); ff = fidx[sel][order]
            ratio = (I[sel] / r[sel])[order]
            b = np.searchsorted(ff, np.arange(nframes + 1))
            for f in range(nframes):
                x = ratio[b[f]:b[f + 1]]
                if len(x) >= 4:
                    k[f] = np.exp(np.mean(np.log(x))) if mode == 'logratio' else np.median(x)
    good = used & (k > 0)
    k = np.where(good, k, np.nan)
    med = np.nanmedian(k)
    k = np.where(np.isnan(k), med, k) / med
    return np.maximum(k, kmin)


def process(fidx, H, I, sig, g=None, nframes=None, laue='2/m', scale='sumdet', weight='equal', reject=None,
            iters=3, cerr=0.5, frame_w=None):
    """Returns unique hkl, merged I, sem, n, frame scales, kept mask."""
    hkl, inv = unique_index(H, laue)
    nu = len(hkl)
    k = frame_scales(fidx, I, sig, inv, nframes, 'none' if scale == 'none' else 'sumdet')
    kobs = k[fidx]
    keep = np.ones(len(I), bool)
    for it in range(iters):
        v = I / kobs; s = sig / kobs
        if weight == 'equal':
            w = np.ones(len(v))
        elif weight == 'k':
            w = kobs ** 2
            w = w / np.median(w)
        elif weight == 'model':        # counting noise plus proportional error
            cnt = np.maximum(np.bincount(inv, minlength=nu), 1)
            ref0 = np.bincount(inv, v, nu) / cnt
            w = 1.0 / (s ** 2 + (cerr * np.clip(ref0[inv], 0, None)) ** 2 + 1e-12)
            w = w / np.median(w)
        if frame_w is not None:
            w = w * frame_w[fidx]
        m, sem, n, keep = robust_merge(v, w, inv, nu, reject)
        if scale in ('sumdet', 'none') or it == iters - 1:
            break
        k = frame_scales(fidx[keep], I[keep], sig[keep], inv[keep], nframes, scale, ref=m)
        kobs = k[fidx]
    return hkl, m, sem, n, k, keep


def half_cc(fidx, H, I, sig, gn, nframes, nsplit=6, nshell=8, seed=0, **kw):
    """Half-set agreement with every processing step repeated inside each half."""
    hkl, inv = unique_index(H, kw.get('laue', '2/m'))
    nu = len(hkl)
    gu = np.zeros(nu); gu[inv] = gn
    edges = np.quantile(gu, np.linspace(0, 1, nshell + 1)); edges[-1] += 1e-9
    cc_all = []; cc_sh = []
    for sp in range(nsplit):
        rng = np.random.default_rng(seed + sp)
        half = rng.integers(0, 2, nframes)
        res = []
        for h in (0, 1):
            m = half[fidx] == h
            hk, mm, sem, n, k, keep = process(fidx[m], H[m], I[m], sig[m], g=gn[m], nframes=nframes, **kw)
            full = np.full(nu, np.nan)
            # map this half's uniques onto the common unique list
            pos = {int(x): i for i, x in enumerate(AM.key(hkl))}
            idx = np.array([pos[int(x)] for x in AM.key(hk)])
            full[idx] = np.where(n > 0, mm, np.nan)
            res.append(full)
        a, b = res
        ok = np.isfinite(a) & np.isfinite(b)
        cc_all.append(np.corrcoef(a[ok], b[ok])[0, 1])
        cc_sh.append([np.corrcoef(a[ok & (gu >= lo) & (gu < hi)], b[ok & (gu >= lo) & (gu < hi)])[0, 1]
                      for lo, hi in zip(edges[:-1], edges[1:])])
    cc_sh = np.array(cc_sh)
    return dict(cc=float(np.mean(cc_all)), shell_mean=float(cc_sh.mean()), shell_sd=float(cc_sh.mean(1).std()),
                shells=cc_sh.mean(0), edges=edges)


def frame_reference_cc(fidx, inv, inv_swap, I, sig, v, gu, nframes, nshell=12, min_n=8):
    """Leave-one-out Spearman correlation of each frame's I/sigma with the shell-
    normalised merged reference, for the current (keep) and exchanged (swap)
    index assignment."""
    from scipy.stats import rankdata
    nu = len(gu)
    tot = np.bincount(inv, v, nu); cnt = np.bincount(inv, minlength=nu)
    edges = np.quantile(gu, np.linspace(0, 1, nshell + 1)); edges[-1] += 1
    shell = np.clip(np.digitize(gu, edges) - 1, 0, nshell - 1)
    order = np.argsort(fidx, kind='stable')
    bounds = np.searchsorted(fidx[order], np.arange(nframes + 1))
    rk = np.full(nframes, np.nan); rs = np.full(nframes, np.nan)

    def sp(a, b):
        ra = rankdata(a); rb = rankdata(b)
        return np.corrcoef(ra, rb)[0, 1]

    for f in range(nframes):
        idx = order[bounds[f]:bounds[f + 1]]
        if len(idx) < min_n:
            continue
        t = tot.copy(); c = cnt.copy()
        np.subtract.at(t, inv[idx], v[idx]); np.subtract.at(c, inv[idx], 1)
        ref = np.where(c > 0, t / np.maximum(c, 1), np.nan)
        sm = np.array([np.nanmean(ref[shell == j]) if np.isfinite(ref[shell == j]).any() else np.nan for j in range(nshell)])
        E = ref / np.maximum(sm[shell], 1e-9)
        y = I[idx] / sig[idx]
        a = E[inv[idx]]
        b = np.where(inv_swap[idx] >= 0, E[np.maximum(inv_swap[idx], 0)], np.nan)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < min_n or np.std(y[ok]) == 0:
            continue
        rk[f] = sp(y[ok], a[ok]); rs[f] = sp(y[ok], b[ok])
    return rk, rs
