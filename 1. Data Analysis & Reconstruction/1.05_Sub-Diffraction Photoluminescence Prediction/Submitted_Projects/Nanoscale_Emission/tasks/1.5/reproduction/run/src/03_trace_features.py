"""Features from the time-resolved electrical traces, and their relation to the published tfp/shift maps.

Two trace sources are read: instfreq.npy (processed instantaneous frequency) and the Inst_Freq dataset inside
wrinkle705_00.h5 (SVD-rebuilt, FFTA 'Fast_Free' product), together with the tfp/shift maps stored in the h5.
Time axis: 10 MHz sampling (0.1 us per sample). The light trigger is at sample 4000 (UW helper; the h5
attributes say 0.40 ms for the parent group and 0.41 ms for the Fast_Free products).
Nothing optical is read here."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, h5py
from scipy.ndimage import uniform_filter1d
import plb

FS, TRIG = 1e7, 4000
tfp_pub = np.load(plb.source_path('tfp.npy')).astype(float)
shift_pub = np.load(plb.source_path('shift.npy')).astype(float)

def features(x, lo):
    """x: (64, 128, n) traces starting at sample index lo. Returns dict of 64 x 128 maps."""
    s = uniform_filter1d(x, 31, axis=-1, mode='nearest')              # 3.1 us boxcar
    k = lambda a, b: slice(a - lo, b - lo)
    base = x[..., k(3000, 3800)].mean(-1)
    seg = s[..., k(3900, 9000)]
    imin = seg.argmin(-1)
    depth = np.take_along_axis(seg, imin[..., None], -1)[..., 0] - base
    t_min = (imin + 3900 - TRIG) / FS
    # falling edge: first sample after 3800 where the smoothed trace is below base + depth/2 (linear interpolation)
    fall = s[..., k(3800, 4600)] - (base + depth / 2)[..., None]
    i1 = np.argmax(fall < 0, -1); i0 = np.maximum(i1 - 1, 0)
    f0, f1 = np.take_along_axis(fall, i0[..., None], -1)[..., 0], np.take_along_axis(fall, i1[..., None], -1)[..., 0]
    t_fall = (i0 + f0 / np.where(f0 - f1 != 0, f0 - f1, 1) + 3800 - TRIG) / FS
    # recovery: first time after the minimum where the trace has recovered half of the dip
    wide = uniform_filter1d(x[..., k(3900, 16000)], 301, axis=-1, mode='nearest') - (base + depth / 2)[..., None]
    idx = np.arange(wide.shape[-1])
    after = (idx[None, None] > imin[..., None]) & (wide > 0)
    t_rec = np.where(after.any(-1), (np.argmax(after, -1) - imin) / FS, np.nan)
    late = x[..., k(14000, 16000)].mean(-1) - base
    area = (s[..., k(4000, 14000)] - base[..., None]).sum(-1) / FS      # Hz s
    # value read at the published tfp (tests "shift = trace value at tfp")
    it = np.clip(np.round(TRIG + tfp_pub * FS).astype(int) - lo, 0, x.shape[-1] - 1)
    at_tfp = np.take_along_axis(s, it[..., None], -1)[..., 0] - base
    return dict(baseline_hz=base, dip_hz=depth, t_min_s=t_min, t_halffall_s=t_fall, t_halfrecover_s=t_rec, late_hz=late,
                area_hz_s=area, value_at_published_tfp_hz=at_tfp)

LO, HI = 3000, 16000
a = np.load(plb.source_path('instfreq.npy'), mmap_mode='r')
assert a.shape == (64, 128, 40000)
xn = np.asarray(a[:, :, LO:HI], dtype=np.float64)
F = {'npy_' + k: v for k, v in features(xn, LO).items()}
mean_npy = xn.reshape(-1, HI - LO).mean(0)
with h5py.File(plb.source_path('wrinkle705_00.h5'), 'r') as f:
    g = f['FF_Group/FF_Avg-SVD_000/Rebuilt_Data_000/Rebuilt_Data-Fast_Free_000']
    xh = g['Inst_Freq'][:, LO:HI].astype(np.float64).reshape(64, 128, HI - LO)
    F['h5_stored_tfp_s'] = g['tfp'][...].astype(float); F['h5_stored_shift_hz'] = g['shift'][...].astype(float)
    h5_height = f['height_000/Raw_Data'][:, 0].reshape(128, 64).T.astype(float)   # stored column-major
    attrs = {k: (v.item() if hasattr(v, 'item') else v) for k, v in g['Inst_Freq'].attrs.items() if not isinstance(v, h5py.Reference)}
    g1 = f['FF_Group/FF_Avg-SVD_000/Rebuilt_Data_001/Rebuilt_Data-Fast_Free_000']
    same001 = bool(np.array_equal(g1['tfp'][...], g['tfp'][...]) and np.array_equal(g1['shift'][...], g['shift'][...]))
F.update({'h5_' + k: v for k, v in features(xh, LO).items()})
mean_h5 = xh.reshape(-1, HI - LO).mean(0)

def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])
def rankcorr(a, b):
    from scipy.stats import spearmanr
    m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m])[0])
table = {}
for k, v in F.items():
    sl = np.polyfit(v[np.isfinite(v)], shift_pub[np.isfinite(v)], 1)
    table[k] = dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v)), r_pub_tfp=corr(v, tfp_pub), rho_pub_tfp=rankcorr(v, tfp_pub),
                    r_pub_shift=corr(v, shift_pub), rho_pub_shift=rankcorr(v, shift_pub), shift_slope=float(sl[0]), shift_offset=float(sl[1]))
# how much of the published tfp do all trace features explain jointly? (ordinary least squares, in-sample R2)
def r2(names, target):
    X = np.column_stack([np.nan_to_num(F[n], nan=np.nanmean(F[n])).ravel() for n in names] + [np.ones(target.size)])
    res = target.ravel() - X @ np.linalg.lstsq(X, target.ravel(), rcond=None)[0]
    return float(1 - res.var() / target.var())
npy_names = [k for k in F if k.startswith('npy_') and 'published' not in k]
h5_names = [k for k in F if k.startswith('h5_') and 'published' not in k]
# lag-1 spatial autocorrelation separates structured maps from pixel noise
def acf1(m):
    m = m - np.nanmean(m); return float(np.nanmean(m[:, 1:] * m[:, :-1]) / np.nanmean(m * m))
summary = dict(sampling_hz=FS, trigger_sample=TRIG, window=[LO, HI], h5_fast_free_attrs=attrs, h5_rebuilt_000_equals_001=same001,
               published=dict(tfp_mean_s=float(tfp_pub.mean()), tfp_sd_s=float(tfp_pub.std()), shift_mean_hz=float(shift_pub.mean()), shift_sd_hz=float(shift_pub.std()),
                              tfp_acf1=acf1(tfp_pub), shift_acf1=acf1(shift_pub), r_tfp_shift=corr(tfp_pub, shift_pub)),
               h5_height_vs_topo=dict(max_abs_diff_m=float(np.abs(h5_height - np.load(plb.source_path('topo.npy'))).max()),
                                      r=corr(h5_height, np.load(plb.source_path('topo.npy')).astype(float))),
               features=table,
               joint_r2=dict(pub_tfp_from_npy=r2(npy_names, tfp_pub), pub_tfp_from_h5=r2(h5_names, tfp_pub), pub_tfp_from_all=r2(npy_names + h5_names, tfp_pub),
                             pub_shift_from_npy=r2(npy_names, shift_pub), pub_shift_from_h5=r2(h5_names, shift_pub)),
               acf1={k: acf1(v) for k, v in F.items()},
               mean_trace_npy=dict(t_min_sample=int(mean_npy[900:6000].argmin() + 3900), dip_hz=float(mean_npy[900:6000].min() - mean_npy[:800].mean())),
               mean_trace_h5=dict(t_min_sample=int(mean_h5[900:6000].argmin() + 3900), dip_hz=float(mean_h5[900:6000].min() - mean_h5[:800].mean())))
np.savez_compressed(plb.OUT / 'trace_features.npz', mean_npy=mean_npy, mean_h5=mean_h5, lo=LO,
                    ex_npy=xn[[50, 10, 30], [50, 100, 20]], ex_h5=xh[[50, 10, 30], [50, 100, 20]], **F)
plb.dump(summary, plb.OUT / 'trace_features.json')
print(f"{'feature':34s} {'mean':>11s} {'sd':>10s} {'r(tfp)':>7s} {'rho(tfp)':>8s} {'r(shift)':>8s} {'acf1':>6s}")
for k, t in table.items():
    print(f"{k:34s} {t['mean']:11.4g} {t['sd']:10.3g} {t['r_pub_tfp']:7.3f} {t['rho_pub_tfp']:8.3f} {t['r_pub_shift']:8.3f} {summary['acf1'][k]:6.2f}")
print({k: v for k, v in summary.items() if k in ('published', 'joint_r2', 'mean_trace_npy', 'mean_trace_h5', 'h5_height_vs_topo', 'h5_rebuilt_000_equals_001')})
