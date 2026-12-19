"""review35 arms 2-3: independent rescoring of the frozen 3.5 schedules (uniform vs power 1.5, 31 PCHIP heights).

Usage: review.py HDF5 OFFSET [OFFSET ...]
Written without reusing equal.py/acq.py code. Own PCHIP (Fritsch-Carlson as in scipy) cross-checked against scipy.
Truth = the measured cube on the panel's z bins. Correlated views of one scan; no specimen independence, no apex truth.
"""
import json, sys, time
import h5py, numpy as np
from scipy.interpolate import PchipInterpolator

H, OFFS = sys.argv[1], [int(a) for a in sys.argv[2:]]
NX = NY = 200
N = NX * NY
K = 31
SIGMA_MED = None


def schedule(L, p):
    s = np.rint(np.linspace(0.0, 1.0, K) ** p * (L - 1)).astype(np.int64)
    assert len(np.unique(s)) == K and s[0] == 0 and s[-1] == L - 1 and np.all(np.diff(s) > 0)
    return s


def pchip_own(xk, Yk, xq):
    """Shape-preserving cubic Hermite, scipy edge rule. Yk: (n, m) samples at xk (m,). Returns (n, len(xq))."""
    h = np.diff(xk)
    d = np.diff(Yk, axis=1) / h
    m = np.zeros_like(Yk)
    w1 = 2 * h[1:] + h[:-1]
    w2 = h[1:] + 2 * h[:-1]
    a, b = d[:, :-1], d[:, 1:]
    same = (np.sign(a) * np.sign(b)) > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        hm = (w1 + w2) / (w1 / a + w2 / b)
    m[:, 1:-1] = np.where(same, hm, 0.0)

    def edge(h0, h1, d0, d1):
        e = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        e = np.where(np.sign(e) != np.sign(d0), 0.0, e)
        flip = (np.sign(d0) != np.sign(d1)) & (np.abs(e) > 3 * np.abs(d0))
        return np.where(flip, 3 * d0, e)
    m[:, 0] = edge(h[0], h[1], d[:, 0], d[:, 1])
    m[:, -1] = edge(h[-1], h[-2], d[:, -1], d[:, -2])
    j = np.clip(np.searchsorted(xk, xq, side='right') - 1, 0, len(xk) - 2)
    t = (xq - xk[j]) / h[j]
    t2, t3 = t * t, t * t * t
    h00, h10, h01, h11 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2
    return Yk[:, j] * h00 + m[:, j] * h[j] * h10 + Yk[:, j + 1] * h01 + m[:, j + 1] * h[j] * h11


def contrast(A, z):
    """Double cumulative trapezoid from the far end (z_max) toward z_min of XY-mean-removed df."""
    a = A - A.mean(axis=0, keepdims=True)
    def cum(b):
        inc = 0.5 * (b[:, 1:] + b[:, :-1]) * np.diff(z)
        c = np.zeros_like(b)
        c[:, :-1] = np.cumsum(inc[:, ::-1], axis=1)[:, ::-1]
        return c
    return cum(cum(a))


def rms(e):
    return float(np.sqrt(np.mean(np.square(e)))) if e.size else float('nan')


def score(z, Y, off):
    L = len(z)
    t0 = time.time()
    sch = {'uniform': schedule(L, 1.0), 'power15': schedule(L, 1.5)}
    measured_any = np.zeros(L, bool)
    for s in sch.values():
        measured_any[s] = True
    common_missing_levels = ~measured_any
    near = (z - z[0]) <= 3.0 + 1e-9
    assert 29 <= near.sum() <= 31, near.sum()
    cref = contrast(Y, z)
    bands = np.array_split(np.arange(L), 10)
    blk = ((np.arange(N) // NX) // 40) * 5 + (np.arange(N) % NX) // 40  # 25 lateral 40x40 blocks
    out = dict(offset=off, levels=L, z_first=float(z[0]), z_last=float(z[-1]), near_levels=int(near.sum()),
               measurements_each=int(N * K), common_missing_points=int(N * common_missing_levels.sum()),
               schedule_z={k: [round(float(v), 4) for v in z[s]] for k, s in sch.items()})
    E = {}
    for k, s in sch.items():
        P = pchip_own(z[s], Y[:, s], z)
        Ps = PchipInterpolator(z[s], Y[:, s], axis=1)(z)
        diff = float(np.max(np.abs(P - Ps)))
        assert diff < 1e-9, (k, diff)
        assert np.array_equal(P[:, s], Y[:, s]) or np.max(np.abs(P[:, s] - Y[:, s])) < 1e-12
        e = P - Y
        E[k] = e
        sse_near, sse_tot = float(np.sum(e[:, near] ** 2)), float(np.sum(e ** 2))
        bsse = np.array([np.sum(e[blk == b] ** 2) for b in range(25)])
        out[k] = dict(
            rmse=rms(e), common_missing_rmse=rms(e[:, common_missing_levels]),
            contrast_rel_l2=float(np.linalg.norm(contrast(P, z) - cref) / np.linalg.norm(cref)),
            near_rmse=rms(e[:, near]), far_rmse=rms(e[:, ~near]), near_sse_share=sse_near / sse_tot,
            band_rmse=[rms(e[:, b]) for b in bands], max_abs=float(np.max(np.abs(e))),
            own_vs_scipy_max_abs=diff, block_sse=bsse.tolist())
        del P, Ps
    u, p = E['uniform'], E['power15']
    pix_u, pix_p = np.sqrt(np.mean(u ** 2, 1)), np.sqrt(np.mean(p ** 2, 1))
    lev_u, lev_p = np.sqrt(np.mean(u ** 2, 0)), np.sqrt(np.mean(p ** 2, 0))
    worse_lev = lev_p > lev_u * (1 + 1e-12)
    with np.errstate(divide='ignore', invalid='ignore'):
        lev_ratio = np.where(lev_u > 0, lev_p / lev_u, np.where(lev_p > 0, np.inf, 1.0))
    rng = np.random.default_rng(35)
    bu, bp = np.array(out['uniform']['block_sse']), np.array(out['power15']['block_sse'])
    idx = rng.integers(0, 25, (4000, 25))
    boot = np.sqrt(bu[idx].sum(1) / bp[idx].sum(1))
    R = out['uniform'], out['power15']
    out['ratios_uniform_over_power'] = dict(
        rmse=R[0]['rmse'] / R[1]['rmse'], common_missing=R[0]['common_missing_rmse'] / R[1]['common_missing_rmse'],
        contrast=R[0]['contrast_rel_l2'] / R[1]['contrast_rel_l2'], near=R[0]['near_rmse'] / R[1]['near_rmse'],
        far=R[0]['far_rmse'] / R[1]['far_rmse'],
        rmse_block_bootstrap_2p5_97p5=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
    out['regressions_power_vs_uniform'] = dict(
        far_rmse_ratio_power_over_uniform=R[1]['far_rmse'] / R[0]['far_rmse'],
        pixels_worse_frac=float(np.mean(pix_p > pix_u)),
        levels_worse=int(worse_lev.sum()), levels_worse_z=[round(float(v), 3) for v in z[worse_lev]][:60],
        worst_level_ratio=float(np.max(lev_ratio[np.isfinite(lev_ratio)])),
        worst_level_z=float(z[np.argmax(np.where(np.isfinite(lev_ratio), lev_ratio, 0))]),
        bands_worse=[i for i in range(10) if R[1]['band_rmse'][i] > R[0]['band_rmse'][i]])
    out['wall_s'] = time.time() - t0
    return out, E


def mask_equal_candidate(L):
    """Points observed by the 3.5 hybrid candidate (offset-0 replication of equal.py's shared-missing set only)."""
    r, c = np.divmod(np.arange(N), NX)
    dense = (r % 5 == 2) & (c % 5 == 2)
    short = ~dense & ((r + c) % 4 == 0)
    obs = np.zeros((N, L), bool)
    obs[dense] = True
    for sub, n in ((short, 19), (~dense & ~short, 20)):
        lv = np.rint(np.linspace(0, 1, n) * (L - 1)).astype(int)
        obs[np.ix_(sub, lv)] = True
    assert obs.sum() == 1600 * L + 9600 * 19 + 28800 * 20
    return obs


res = dict(hdf5=H, offsets=OFFS, panels=[])
t_all = time.time()
with h5py.File(H, 'r') as f:
    zall = f['z'][:]
    sig = f['Noise/FrequencyShift/sigmaMeasured'][:]
    SIGMA_MED = float(np.median(sig))
    res['sigma_measured_median_Hz'] = SIGMA_MED
    for off in OFFS:
        t0 = time.time()
        z = zall[off::10]
        Y = f['FrequencyShift'][:, :, off::10].astype(np.float64).reshape(N, len(z))
        read_s = time.time() - t0
        assert np.all(np.diff(z) > 0) and np.isfinite(Y).all()
        out, E = score(z, Y, off)
        out['read_s'] = read_s
        out['power15_common_missing_over_sigma_med'] = out['power15']['common_missing_rmse'] / SIGMA_MED
        out['uniform_common_missing_over_sigma_med'] = out['uniform']['common_missing_rmse'] / SIGMA_MED
        if off == 0:
            obs = mask_equal_candidate(len(z))
            for k, s in (('uniform', schedule(len(z), 1.0)), ('power15', schedule(len(z), 1.5))):
                obs[:, s] = True
            out['equal_py_shared_missing'] = dict(points=int((~obs).sum()),
                                                  **{k: rms(E[k][~obs]) for k in E})
            ref = dict(uniform=dict(rmse=0.0336497227846274, sm=0.032701600286112444, c=0.03171320833362616),
                       power15=dict(rmse=0.01284000537997824, sm=0.013849310845712587, c=0.015248258573122054))
            rel = {}
            for k in ref:
                rel[k] = dict(rmse=abs(out[k]['rmse'] / ref[k]['rmse'] - 1),
                              shared_missing=abs(out['equal_py_shared_missing'][k] / ref[k]['sm'] - 1),
                              contrast=abs(out[k]['contrast_rel_l2'] / ref[k]['c'] - 1))
            out['replication_rel_err_vs_receipt02'] = rel
            out['R1_replicates'] = bool(max(v for d in rel.values() for v in d.values()) < 1e-9)
            out['common_points_receipt02'] = 8678400
        res['panels'].append(out)
        del Y, E
fresh = [p for p in res['panels'] if p['offset'] != 0]
if fresh:
    rr = [p['ratios_uniform_over_power'] for p in fresh]
    res['R2_transfer'] = bool(all(r['rmse'] >= 2 and r['common_missing'] >= 2 and r['contrast'] > 1 for r in rr))
    res['R3_ten_x'] = bool(all(r['rmse'] >= 10 for r in rr))
    res['R4_iid_sigma_floor_falsified'] = bool(all(p['power15_common_missing_over_sigma_med'] < 0.5 for p in fresh))
    res['R5_far_regression'] = bool(any(p['regressions_power_vs_uniform']['far_rmse_ratio_power_over_uniform'] > 1 for p in fresh))
res['wall_s'] = time.time() - t_all
print(json.dumps(res, allow_nan=False))
