"""Native-channel, material-aware measurement proposals; never instrument commands."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from scipy.stats import rankdata

@dataclass(frozen=True)
class Policy:
    goal: str
    channels: tuple
    method: str
    action: str
    followup: str

POLICIES = {
    'polymer_fine': Policy('mechanical_contrast', ('FIRE stiffness',), 'gradient',
        'Review native FIRE contrast and repeat local FIRE/force mapping',
        'Verify calibration, topography cross-talk and alignment before interpreting polymer domains'),
    'polymer_broad': Policy('mechanical_contrast', ('FIRE stiffness',), 'gradient',
        'Review native FIRE contrast and repeat local FIRE/force mapping',
        'Verify calibration, topography cross-talk and alignment before interpreting polymer domains'),
    'wire_afm': Policy('ta_signal_anomaly', ('EDS Ta',), 'high_signal',
        'Review native Ta map and acquire local EDS spectrum if accessible',
        'Confirm scan size and EDS-to-SEM alignment before correlated AFM; do not infer Ta concentration'),
    'wire_700um_survey': Policy('nb_sn_survey', ('EDS Nb', 'EDS Sn'), 'joint_high_signal',
        'Review native Nb/Sn maps and local EDS spectrum',
        'After independent coordinate verification, consider targeted SEM and new AFM scan'),
}

def same_native_grid(a, b):
    """Strict metadata agreement, not independent registration validation."""
    if a is None or b is None:
        return False
    return ((a.nx, a.ny) == (b.nx, b.ny) and
            np.allclose([a.x0,a.y0,a.dx,a.dy], [b.x0,b.y0,b.dx,b.dy], rtol=0, atol=1e-6))

def percentile_map(a):
    a = np.asarray(a, float)
    if a.ndim != 2:
        raise ValueError('Expected a two-dimensional channel')
    ok = np.isfinite(a)
    if not ok.any() or np.ptp(a[ok]) == 0:
        raise ValueError('No informative finite contrast in channel')
    out = np.full(a.shape, np.nan)
    out[ok] = (rankdata(a[ok], method='average') - 0.5) / ok.sum()
    return out

def gradient_percentiles(a):
    """Native pixel gradient magnitude; relative response, not mechanical modulus."""
    a = np.asarray(a, float)
    if a.ndim != 2 or min(a.shape) < 3:
        raise ValueError('Gradient requires a 2D image >=3 pixels per axis')
    a = np.where(np.isfinite(a), a, np.nan)
    gy, gx = np.gradient(a)
    g = np.hypot(gx, gy)
    g[~np.isfinite(a)] = np.nan
    return percentile_map(g)

def score_channels(policy, maps, grids):
    if not all(name in maps for name in policy.channels):
        raise ValueError('Required channels missing')
    names = policy.channels
    arrays = [np.asarray(maps[name], float) for name in names]
    for name, a in zip(names, arrays):
        if a.ndim != 2:
            raise ValueError(f'{name}: not a 2D map')
        g = grids.get(name)
        if g is not None and (g.ny,g.nx) != a.shape:
            raise ValueError(f'{name}: metadata dimensions disagree with array')
    if len(names) > 1 and any(not same_native_grid(grids.get(names[0]), grids.get(n)) for n in names[1:]):
        raise ValueError('Required maps do not share documented native grid; joint ranking blocked')
    ranks = {n: (gradient_percentiles(a) if policy.method == 'gradient' else percentile_map(a)) for n,a in zip(names,arrays)}
    score = np.minimum.reduce([ranks[n] for n in names])
    return score, ranks

def rank_regions(score, budget=5, half_width=10, min_coverage=.8):
    """Greedy non-overlapping equal-sized square ROIs, finite-area mean score."""
    a = np.asarray(score,float)
    if a.ndim != 2 or budget < 1 or half_width < 1 or not 0 < min_coverage <= 1:
        raise ValueError('Invalid ROI settings')
    w = 2*half_width+1
    if min(a.shape) < w:
        raise ValueError('ROI exceeds image dimensions')
    valid = np.isfinite(a)
    cov = np.clip(uniform_filter(valid.astype(float), size=w, mode='constant'), 0, 1)
    num = uniform_filter(np.where(valid,a,0.), size=w, mode='constant')
    mean = np.divide(num,cov,out=np.full_like(a,np.nan),where=cov>0)
    eligible = (cov >= min_coverage-1e-12) & np.isfinite(mean)
    h=half_width
    eligible[:h,:]=False; eligible[-h:,:]=False; eligible[:,:h]=False; eligible[:,-h:]=False
    work = np.where(eligible,mean,-np.inf)
    rows=[]
    for i in range(budget):
        j = int(np.argmax(work)); y,x = np.unravel_index(j,work.shape)
        if not np.isfinite(work[y,x]): break
        rows.append(dict(priority=i+1,x_native_px=int(x),y_native_px=int(y),half_width_px=h,
                         score=float(mean[y,x]),finite_fraction=float(cov[y,x])))
        # Two closed squares intersect iff both coordinate separations <= 2h.
        work[max(0,y-2*h):y+2*h+1,max(0,x-2*h):x+2*h+1]=-np.inf
    return pd.DataFrame(rows,columns=['priority','x_native_px','y_native_px','half_width_px','score','finite_fraction']), int(eligible.sum())

def quality_notes(field, summary):
    flag = str(summary.get('registration_flag','UNKNOWN'))
    if field=='wire_700um_survey':
        return 'NO_AFM; REVIEW COORDINATES BEFORE ACQUISITION', 'No AFM acquired in overview; no measured height or roughness available.'
    if field=='wire_afm':
        return 'BLOCKED CROSS-MODAL TARGETING', 'AFM scale inferred from EDS; reported 60 um versus inferred ~20 um; SE-to-EDS unverified.'
    return 'BLOCKED CROSS-MODAL TARGETING', f'Upstream registration: {flag}. FIRE contrast is relative and not calibrated stiffness or polymer identity.'
