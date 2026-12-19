"""Code cells extracted from viral_fingerprint_screening.ipynb (read-only copy)."""


# ===== [markdown cell 0] ========================================
# # Viral motion fingerprint — representative feature screening
# Exploratory screening, not clustering. Uses the **same 274 candidate feature definitions** as the three-track preview, without changing their thresholds or correcting supplied D values. Default: 5,000 cleaned Dataset A tracks, proportional stratification by well (largest-remainder allocation). Change `POPULATION` to `landing` for Dataset B/C. No imputation, scaling, feature removal or clustering. NaN and infinite values are distinguished in the exported diagnostics.
# 
# The extracted features are provisional: a feature can be available yet unreliable. Original DC-MSS D may have a frame/time unit discrepancy; the diagnostic at the end tests this hypothesis but does not correct the dataset. 
# The diffusion-unit and missing-frame diagnostic also tests the five-lag DC-MSS estimator at segment level, motivated by the exact reproduction in the first three tracks. It does not change any of the 274 candidates.


# ===== [code cell 1] ============================================
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from scipy.stats import kurtosis, skew
from IPython.display import display

# EDIT if your notebook is not in the project folder:
ROOT = Path.cwd() / "cleaned_data"
ROOT = Path(r"C:\PROJECT_ROOT\cleaned_data")
POPULATION = "all"       # "all" or "landing"
N_SAMPLE = 5000
SEED = 42
MIN_CORR_PAIRS = 100
HIGH_CORR = 0.90
OUTPUT = ROOT / f"feature_screen_{POPULATION}_{N_SAMPLE}_{SEED}"
STATE_COL = "class_final"  # alternative: "class_dcmss"
STATES = ["immobile", "confined", "free", "directed"]
MIN_PAIRS = 8           # exploratory support for a short-lag estimate
MIN_MOMENT_PAIRS = 20   # higher moments are noisier
MAX_MSD_LAG_S = 0.20    # common physical fitting horizon; also <= duration/4
MIN_FIT_LAGS = 3
REFERENCE_LAGS_S = [0.05, 0.10, 0.20]
LAG_REL_TOL = 0.15     # nearest frame lag only if close enough; no interpolation
EARLY_WINDOW_S = 0.5   # fixed physical window, require full coverage in time

pd.set_option("display.max_rows", 80)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:.6g}")
import warnings, time
import json


# ===== [markdown cell 2] ========================================
# ## 1. Helpers and input validation
# All lags are frame differences, converted into seconds using the movie's frame interval. A lagged pair can span a gap if both endpoints are observed. One-frame step and turning-angle statistics use only genuinely adjacent observations. Missing or unsupported features remain NaN, while actual zero counts remain zero.


# ===== [code cell 3] ============================================
def num(x):
    try: return float(x) if pd.notna(x) else np.nan
    except (ValueError, TypeError): return np.nan

def divide(a, b):
    return a / b if np.isfinite(a) and np.isfinite(b) and b != 0 else np.nan

def finite(v):
    a = pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return a[np.isfinite(a)]

def stats(v, min_n=1):
    a = finite(v)
    keys = ['mean','median','sd','iqr','p90','p95','cv','min','max']
    if len(a) < min_n: return dict.fromkeys(keys, np.nan)
    sd = np.std(a, ddof=1) if len(a)>1 else np.nan
    return dict(mean=np.mean(a), median=np.median(a), sd=sd,
                iqr=np.percentile(a,75)-np.percentile(a,25), p90=np.percentile(a,90),
                p95=np.percentile(a,95), cv=divide(sd,np.mean(a)), min=a.min(), max=a.max())

def entropy(p):
    p = finite(p); p = p[p>0]
    return -np.sum(p*np.log(p)) if len(p) else np.nan

def weighted_mean(v,w):
    v,w = (pd.to_numeric(pd.Series(a), errors="coerce").to_numpy(dtype=float, na_value=np.nan) for a in (v,w))
    ok=np.isfinite(v)&np.isfinite(w)&(w>0)
    return np.average(v[ok], weights=w[ok]) if ok.any() else np.nan

def lag_vectors(fr, xy, k):
    j = np.searchsorted(fr, fr+k)
    i = np.flatnonzero(j<len(fr)); j=j[i]
    hit = fr[j]==fr[i]+k
    return xy[j[hit]]-xy[i[hit]]

def validate_inputs(tr, sp, sg):
    sp = sp.sort_values('frame').reset_index(drop=True)
    sg = sg.sort_values('seg_idx').reset_index(drop=True)
    fr = sp.frame.to_numpy(dtype=int); xy=sp[['x','y']].to_numpy(float)
    dt=float(tr.frame_interval_s)
    if len(fr)!=int(tr.n_spots) or len(fr)<2 or np.any(np.diff(fr)<=0):
        raise ValueError(f"Spot count/frame problem: {tr.track_id}")
    if not np.isfinite(xy).all() or not np.isfinite(dt) or dt<=0:
        raise ValueError(f"Invalid coordinates/dt: {tr.track_id}")
    if not np.allclose(sp.time_s.to_numpy(float)-sp.time_s.iloc[0],(fr-fr[0])*dt,atol=1e-5,rtol=1e-5):
        raise ValueError(f"Time/frame mismatch: {tr.track_id}")
    if len(sg)==0 or not sg[STATE_COL].isin(STATES).all():
        raise ValueError(f"Missing or unexpected segment state: {tr.track_id}")
    if sg.start_idx.iloc[0]!=1 or sg.end_idx.iloc[-1]!=len(fr):
        raise ValueError(f"Incomplete segment coverage: {tr.track_id}")
    if np.any(sg.start_idx.to_numpy()[1:] != sg.end_idx.to_numpy()[:-1]):
        raise ValueError(f"Segment boundaries do not share a point: {tr.track_id}")
    for s in sg.itertuples():
        a,b=int(s.start_idx)-1,int(s.end_idx)-1
        if not (0<=a<=b<len(fr)) or s.n_points!=b-a+1 or s.start_frame!=fr[a] or s.end_frame!=fr[b]:
            raise ValueError(f"Segment index/frame mismatch: {tr.track_id}")
    return sp,sg,fr,xy,dt

def apparent_d(fr,xy,dt):
    v=lag_vectors(fr,xy,1); r2=np.sum(v*v,axis=1)
    return (np.mean(r2)/(4*dt) if len(r2)>=MIN_PAIRS else np.nan),len(r2)


# ===== [markdown cell 4] ========================================
# ## 2. F1 — Coordinate-based physical fingerprint
# - `D_app_lag1` uses mean squared one-frame displacement divided by 4 dt (no localization-error or drift correction).
# - `D_linear` is a short-lag linear MSD slope / 4 with a free intercept. Negative slopes are flagged, not used as physical D.
# - `alpha`, `D_alpha` use an unweighted log-log power-law fit (no offset). At least 3 supported positive lag values. `D_alpha` has units µm²/s^alpha. These fits are exploratory, not identical to DC-MSS or Pinholt's fitting routine. No naive fit p-value: overlapping MSD estimates are correlated.
# - Geometry uses the observed positions. Observed polyline chord length, straightness, efficiency and fractal dimension bridge gaps geometrically, NOT via interpolated points; they are labelled `observed` and should be tested for gap bias. `path_adjacent` excludes gap-spanning chords.
# - Gaussianity is the 2D radial non-Gaussian parameter, kurtosis of positions uses Pearson (Gaussian = 3). Trappedness uses a Wagner/Saxton-inspired expression with D_app and half the maximum pair distance; it is an index, not a calibrated probability, and can be negative.
# - Fixed physical lags use nearest integer frame lag only within tolerance; actual lag and number of pairs are shown separately as QC.


# ===== [code cell 5] ============================================
def physical_features(fr,xy,dt):
    n=len(fr); T=(fr[-1]-fr[0])*dt
    f={}; q={'n_spots':n,'duration_s':T,'frame_interval_s':dt,
             'gap_fraction':1-n/(fr[-1]-fr[0]+1),'below_30_spots':n<30}
    delta=np.diff(xy,axis=0); gap=np.diff(fr); lengths=np.linalg.norm(delta,axis=1)
    adj=gap==1; steps=lengths[adj]; r2=steps**2
    f['D_app_lag1'],q['n_lag1_pairs']=apparent_d(fr,xy,dt)
    for k,v in stats(steps,MIN_PAIRS).items(): f['step_um_'+k]=v
    for k,v in stats(steps/dt,MIN_PAIRS).items(): f['apparent_speed_um_s_'+k]=v
    f['step_skew']=skew(steps,bias=False) if len(steps)>=MIN_MOMENT_PAIRS and np.std(steps)>0 else np.nan
    f['step_kurtosis_pearson']=kurtosis(steps,fisher=False,bias=False) if len(steps)>=MIN_MOMENT_PAIRS and np.std(steps)>0 else np.nan
    f['gaussianity_2d']=divide(np.mean(r2**2),2*np.mean(r2)**2)-1 if len(r2)>=MIN_MOMENT_PAIRS else np.nan
    # Actual frame-lag MSD table; pairs at each lag can overlap.
    maxk=int(np.floor(min(MAX_MSD_LAG_S,T/4)/dt+1e-9))
    refk=[max(1,round(t/dt)) for t in REFERENCE_LAGS_S]
    ks=sorted(set(range(1,maxk+1))|set(refk))
    records=[]; moments={}
    for k in ks:
        r=np.linalg.norm(lag_vectors(fr,xy,k),axis=1)
        records.append((k,k*dt,len(r),np.mean(r*r) if len(r) else np.nan))
        moments[k]=[np.mean(r**m) if len(r)>=MIN_MOMENT_PAIRS else np.nan for m in range(1,7)]
    msd=pd.DataFrame(records,columns=['lag_frames','lag_s','n_pairs','msd_um2'])
    fit=msd[(msd.lag_frames<=maxk)&(msd.n_pairs>=MIN_PAIRS)&(msd.msd_um2>0)]
    q['n_fit_lags']=len(fit); q['fit_max_lag_s']=fit.lag_s.max()
    f.update(dict(D_linear=np.nan,alpha=np.nan,D_alpha=np.nan,mean_fit_msd_um2=np.nan,msd_ratio_mean=np.nan,mss_slope=np.nan))
    q.update(dict(msd_linear_intercept_um2=np.nan,msd_linear_slope=np.nan,msd_logfit_r2=np.nan))
    if len(fit)>=MIN_FIT_LAGS:
        x=fit.lag_s.to_numpy(); y=fit.msd_um2.to_numpy()
        slope,inter=np.polyfit(x,y,1); q['msd_linear_slope']=slope; q['msd_linear_intercept_um2']=inter
        f['D_linear']=slope/4 if slope>=0 else np.nan
        lx,ly=np.log(x),np.log(y); alpha,logc=np.polyfit(lx,ly,1)
        f['alpha']=alpha; f['D_alpha']=np.exp(logc)/4
        q['msd_logfit_r2']=1-divide(np.sum((ly-alpha*lx-logc)**2),np.sum((ly-ly.mean())**2))
        f['mean_fit_msd_um2']=np.mean(y)
        # Adjacent AVAILABLE fitted lags, normalized ratio; Brownian ~0.
        f['msd_ratio_mean']=np.mean(y[:-1]/y[1:]-x[:-1]/x[1:])
    for t,k in zip(REFERENCE_LAGS_S,refk):
        label=f'{round(t*1000)}ms'; row=msd.loc[msd.lag_frames==k].iloc[0]
        ok=abs(k*dt-t)<=LAG_REL_TOL*t and row.n_pairs>=MIN_PAIRS
        f['msd_'+label+'_um2']=row.msd_um2 if ok else np.nan
        q['msd_'+label+'_actual_lag_s']=k*dt; q['msd_'+label+'_pairs']=row.n_pairs
        f['fitted_msd_'+label+'_um2']=4*f['D_alpha']*t**f['alpha'] if len(fit)>=MIN_FIT_LAGS and fit.lag_s.min()<=t<=fit.lag_s.max() else np.nan
    exps=[]
    for m in range(1,7):
        rows=[(k*dt,moments[k][m-1]) for k in ks if k<=maxk and np.isfinite(moments[k][m-1]) and moments[k][m-1]>0]
        exponent=np.nan
        if len(rows)>=MIN_FIT_LAGS:
            a,b=np.array(rows).T; exponent=np.polyfit(np.log(a),np.log(b),1)[0]
        f[f'moment_scaling_q{m}']=exponent; exps.append(exponent)
    if np.isfinite(exps).all(): f['mss_slope']=np.polyfit(np.arange(1,7),exps,1)[0]
    # Geometry, invariant to translation except axis-aligned bounding box.
    net=np.linalg.norm(xy[-1]-xy[0]); L=lengths.sum()
    centered=xy-xy.mean(axis=0); radii=np.linalg.norm(centered,axis=1)
    eig,vec=np.linalg.eigh(centered.T@centered/n); eig=np.maximum(eig,0)
    f.update(dict(net_displacement_um=net,net_rate_um_s=divide(net,T),
                  path_observed_um=L,path_adjacent_um=steps.sum(),
                  radius_gyration_um=np.sqrt(eig.sum()),mean_radius_um=radii.mean(),
                  max_excursion_um=np.linalg.norm(xy-xy[0],axis=1).max(),
                  bbox_x_um=np.ptp(xy[:,0]),bbox_y_um=np.ptp(xy[:,1]),
                  bbox_diagonal_um=np.linalg.norm(np.ptp(xy,axis=0)),
                  straightness_observed=divide(net,L),
                  efficiency_observed=divide(net**2,(n-1)*np.sum(lengths**2))))
    f['asymmetry_wagner']=-np.log(1-divide((eig[1]-eig[0])**2,2*eig.sum()**2)) if eig.sum()>0 else np.nan
    proj=centered@vec[:,-1]
    f['projected_position_kurtosis_pearson']=kurtosis(proj,fisher=False,bias=False) if n>=MIN_MOMENT_PAIRS and np.std(proj)>0 else np.nan
    try:
        hull=ConvexHull(xy); vertices=xy[hull.vertices]
        f['hull_area_um2']=hull.volume; f['hull_perimeter_um']=hull.area
    except QhullError:
        vertices=xy; f['hull_area_um2']=0.; f['hull_perimeter_um']=np.nan
    diameter=pdist(vertices).max() if len(vertices)>1 else 0.
    f['max_pairwise_distance_um']=diameter
    den=np.log(n-1)+np.log(diameter/L) if L>0 and diameter>0 else np.nan
    f['fractal_dimension_observed']=divide(np.log(n-1),den) if den>0 else np.nan
    f['trappedness_proxy_raw']=1-np.exp(0.2048-0.25117*f['D_app_lag1']*T/(diameter/2)**2) if diameter>0 else np.nan
    # Angles require truly consecutive triplets with nonzero steps.
    ok=adj[:-1]&adj[1:]&(lengths[:-1]>0)&(lengths[1:]>0)
    a,b=delta[:-1][ok],delta[1:][ok]
    q['n_valid_triplets']=int(np.sum(adj[:-1]&adj[1:])); q['n_nonzero_angle_triplets']=len(a)
    cos=np.clip(np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)),-1,1)
    ang=np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],np.sum(a*b,axis=1))
    f['turn_mean_cos']=np.mean(cos) if len(cos)>=MIN_PAIRS else np.nan
    f['turn_circular_variance']=1-abs(np.mean(np.exp(1j*ang))) if len(ang)>=MIN_PAIRS else np.nan
    f['backtracking_fraction']=np.mean(cos<0) if len(cos)>=MIN_PAIRS else np.nan
    f['displacement_autocorr_lag1']=divide(np.mean(np.sum(a*b,axis=1)),np.mean(r2)) if len(a)>=MIN_PAIRS else np.nan
    return f,q,msd


# ===== [markdown cell 6] ========================================
# ## 3. F2 — State-based fingerprint
# Use segment labels from the selected state column. Point occupancies (original track metadata) and recomputed occupancies are kept separate. Shared boundary intervals are counted once using `end_idx - start_idx`. Time occupancies include internal gaps under the original segment-continuity assumption. Segment D and other supplied descriptors are not recalculated. State-specific missing values stay NaN, even when the corresponding occupancy is zero. D variability is undefined for a single segment.


# ===== [code cell 7] ============================================
def state_features(tr,sg,fr,xy,dt):
    f={}; q={}; T=(fr[-1]-fr[0])*dt
    sg=sg.copy(); sg['interval_weight']=sg.end_idx-sg.start_idx
    sg['time_weight']=(sg.end_frame-sg.start_frame)*dt
    labels=sg[STATE_COL]
    for s in STATES:
        f[f'original_frac_{s}']=num(tr.get('frac_'+s,np.nan)) # original All/class_final metadata
        sub=sg[labels==s]
        f[f'point_interval_frac_{s}']=divide(sub.interval_weight.sum(),sg.interval_weight.sum())
        f[f'time_frac_{s}']=divide(sub.time_weight.sum(),T)
    p=np.array([f[f'time_frac_{s}'] for s in STATES]); f['occupancy_entropy']=entropy(p)/np.log(4)
    f['dominant_state']=STATES[int(np.argmax(p))]; f['dominant_frac']=np.max(p)
    f['n_distinct_states']=int(labels.nunique()); f['restricted_time_frac']=p[0]+p[1]
    # Finite supplied D values, not a whole-track Brownian diffusion estimator.
    cols=['D','mss_slope']+[f'gen_D_moment{i}' for i in range(1,7)]+[f'scaling_power_moment{i}' for i in range(1,7)]
    for s in ['global']+STATES:
        sub=sg if s=='global' else sg[labels==s]
        q[f'n_segments_{s}']=len(sub)
        for col in cols:
            if col not in sub: continue
            v=finite(sub[col]); f[f'{s}_{col}_median']=np.median(v) if len(v) else np.nan
            if col in ['D','mss_slope']:
                f[f'{s}_{col}_time_weighted_mean']=weighted_mean(sub[col],sub.time_weight)
                f[f'{s}_{col}_sd']=np.std(v,ddof=1) if len(v)>1 else np.nan
                q[f'{s}_{col}_n_valid']=len(v)
        if s=='global': continue
        # Use one-frame displacements only, within each original segment.
        # Shared boundary point is used in two different intervals, never twice in the same interval.
        steps=[]
        for seg in sub.itertuples():
            a,b=int(seg.start_idx)-1,int(seg.end_idx)
            steps.extend(np.linalg.norm(lag_vectors(fr[a:b],xy[a:b],1),axis=1))
        steps=np.array(steps); q[f'{s}_n_adjacent_pairs']=len(steps)
        f[f'{s}_D_app_lag1']=np.mean(steps**2)/(4*dt) if len(steps)>=MIN_PAIRS else np.nan
        f[f'{s}_step_median_um']=np.median(steps) if len(steps)>=MIN_PAIRS else np.nan
        f[f'{s}_speed_median_um_s']=np.median(steps)/dt if len(steps)>=MIN_PAIRS else np.nan
    radius=finite(sg.loc[labels=='confined','conf_radius']) if 'conf_radius' in sg else np.array([])
    radius=radius[radius>0]
    f['confined_radius_median_um']=np.median(radius) if len(radius) else np.nan
    f['confined_radius_sd_um']=np.std(radius,ddof=1) if len(radius)>1 else np.nan
    q['n_valid_confined_radii']=len(radius)
    q['sum_time_occupancy']=p.sum()
    q['occupancy_sum_ok']=np.isclose(p.sum(),1)
    return f,q


# ===== [markdown cell 8] ========================================
# ## 4. F3 — Temporal fingerprint
# Merge adjacent segments only when their selected state labels agree. Dwell times are observed run durations, not true lifetimes. Transition counts/rates can be zero; transition entropy and conditional probabilities are undefined without relevant transitions. First hitting time is zero if already in the target state, NaN if never observed (with separate event/censor information). For early/late mobility, require full 0.5 s windows and enough adjacent pairs; do not compare overlapping initial/final windows for the change feature. The same alignment is useful for both populations, but first detection is not proven attachment.


# ===== [code cell 9] ============================================
def temporal_features(tr,sg,fr,xy,dt):
    T=(fr[-1]-fr[0])*dt; times=(fr-fr[0])*dt
    f={}; q={}; s=sg.copy()
    s['run_id']=s[STATE_COL].ne(s[STATE_COL].shift()).cumsum()
    runs=s.groupby('run_id',sort=False).agg(state=(STATE_COL,'first'),start_frame=('start_frame','first'),end_frame=('end_frame','last')).reset_index(drop=True)
    runs['start_s']=(runs.start_frame-fr[0])*dt; runs['end_s']=(runs.end_frame-fr[0])*dt
    runs['duration_s']=runs.end_s-runs.start_s
    runs['left_boundary']=False; runs.loc[0,'left_boundary']=True
    runs['right_boundary']=False; runs.loc[len(runs)-1,'right_boundary']=True
    st=runs.state.to_list(); d=runs.duration_s.to_numpy()
    f.update(dict(original_n_segments=len(sg),original_switch_rate=num(tr.get('switch_Srate_all',np.nan)),
                  original_switch_segment_count=num(tr.get('switch_Numsegments_all',np.nan)),
                  n_state_runs=len(st),n_transitions=len(st)-1,switching_rate_per_s=divide(len(st)-1,T),
                  has_switch=int(len(st)>1),first_state=st[0],final_state=st[-1],
                  first_transition=st[0]+'->'+st[1] if len(st)>1 else None,
                  first_state_duration_s=d[0],last_state_duration_s=d[-1],
                  longest_run_fraction=divide(d.max(),T),time_to_first_transition_s=d[0] if len(st)>1 else np.nan,
                  dwell_mean_s=d.mean(),dwell_median_s=np.median(d),dwell_max_s=d.max(),
                  dwell_sd_s=np.std(d,ddof=1) if len(d)>1 else np.nan))
    counts={(a,b):0 for a in STATES for b in STATES if a!=b}
    for a,b in zip(st[:-1],st[1:]): counts[(a,b)]+=1
    for (a,b),v in counts.items():
        f[f'transition_{a}_to_{b}_count']=v
        f[f'transition_{a}_to_{b}_per_s']=divide(v,T)
        f[f'transition_{a}_to_{b}_conditional']=divide(v,sum(c for (x,y),c in counts.items() if x==a))
    f['transition_entropy']=entropy(np.array(list(counts.values()))/(len(st)-1)) if len(st)>1 else np.nan
    f['n_toward_immobile']=sum(c for (a,b),c in counts.items() if b=='immobile')
    f['n_away_immobile']=sum(c for (a,b),c in counts.items() if a=='immobile')
    f['n_immediate_reversals']=sum(a==c for a,b,c in zip(st[:-2],st[1:-1],st[2:]))
    for state in STATES:
        rr=runs[runs.state==state]; v=rr.duration_s.to_numpy()
        f[f'{state}_dwell_median_s']=np.median(v) if len(v) else np.nan
        f[f'{state}_dwell_max_s']=v.max() if len(v) else np.nan
        f[f'time_to_first_{state}_s']=rr.start_s.iloc[0] if len(rr) else np.nan
        q[f'first_{state}_observed']=bool(len(rr)); q[f'first_{state}_followup_s']=T
    q['first_transition_observed']=len(st)>1; q['first_transition_followup_s']=T
    if 'immobile' in st:
        i=st.index('immobile')
        f['time_to_first_release_from_immobile_s']=runs.end_s.iloc[i] if i<len(st)-1 else np.nan
        q['release_from_immobile_observed']=i<len(st)-1
        t=runs.start_s.iloc[i]; m=times<=t+1e-9
        f['max_excursion_before_immobile_um']=np.linalg.norm(xy[m]-xy[0],axis=1).max()
    else:
        f['time_to_first_release_from_immobile_s']=np.nan; q['release_from_immobile_observed']=False
        f['max_excursion_before_immobile_um']=np.nan
    # Fixed windows; time occupancy is based on overlap with observed runs.
    W=EARLY_WINDOW_S
    for key,start,end in [('early',0,W),('late',T-W,T)]:
        full=T>=W; m=(times>=start-1e-9)&(times<=end+1e-9)
        v,pairs=apparent_d(fr[m],xy[m],dt) if full and m.sum()>=2 else (np.nan,0)
        f[key+'_D_app']=v; q[key+'_n_pairs']=pairs; q[key+'_window_full']=full
        if full:
            overlap=np.maximum(0,np.minimum(runs.end_s,end)-np.maximum(runs.start_s,start))
        for state in STATES:
            f[key+'_time_frac_'+state]=overlap[runs.state==state].sum()/W if full else np.nan
    q['early_late_nonoverlap']=T>=2*W
    f['late_minus_early_D']=f['late_D_app']-f['early_D_app'] if T>=2*W else np.nan
    f['late_over_early_D']=divide(f['late_D_app'],f['early_D_app']) if T>=2*W else np.nan
    for state in STATES:
        f['late_minus_early_frac_'+state]=f['late_time_frac_'+state]-f['early_time_frac_'+state] if T>=2*W else np.nan
    # Non-overlapping local windows; no padding of final incomplete window.
    vals=[]; mids=[]
    for i in range(int(np.floor(T/W+1e-9))):
        m=(times>=i*W-1e-9)&(times<=(i+1)*W+1e-9)
        if m.sum()>=2:
            v,_=apparent_d(fr[m],xy[m],dt)
            if np.isfinite(v): vals.append(v); mids.append((i+.5)*W)
    q['n_local_D_windows']=len(vals)
    f['local_D_sd']=np.std(vals,ddof=1) if len(vals)>=2 else np.nan
    f['local_D_slope_per_s']=np.polyfit(mids,vals,1)[0] if len(vals)>=3 else np.nan
    return f,q,runs


# ===== [markdown cell 10] ========================================
# ## 5. Select a reproducible sample
# Sample proportionally to the number of cleaned tracks in each well, without replacement. This is for screening under the natural retained distribution, not balanced clustering. The largest-remainder allocation gives exactly the requested sample size. Small or rare subgroups can still have few observations; use their counts when interpreting results.


# ===== [code cell 11] ============================================
folder = ROOT / 'datasets' / POPULATION
track_path = folder / 'tracks.parquet'
segment_path = folder / ('segments_all.parquet' if POPULATION == 'landing' else 'segments.parquet')
tracks = pd.read_parquet(track_path)
assert tracks.track_id.is_unique
assert tracks.well_id.notna().all()
assert N_SAMPLE > 0
n = min(N_SAMPLE, len(tracks))
counts = tracks.groupby('well_id', sort=True).size()
quota = counts * n / len(tracks)
allocation = np.floor(quota).astype(int)
remaining = n - allocation.sum()
allocation.loc[(quota-allocation).sort_values(ascending=False,kind='stable').index[:remaining]] += 1
selected = pd.concat([g.sample(n=int(allocation.loc[w]), random_state=SEED+i)
                      for i,(w,g) in enumerate(tracks.groupby('well_id',sort=True))], ignore_index=True)
assert len(selected)==n and selected.track_id.is_unique
ids = selected.track_id.tolist()
OUTPUT.mkdir(parents=True, exist_ok=True)
representation = pd.DataFrame({'N_population': counts, 'N_sample': allocation})
representation['population_pct'] = counts/len(tracks)*100
representation['sample_pct'] = allocation/n*100
display(representation.round(2))
selected.to_parquet(OUTPUT/'sample_tracks.parquet',index=False)
print(f'Selected {n:,} / {len(tracks):,} trajectories from {len(counts)} wells.')


# ===== [markdown cell 12] ========================================
# ## 6. Extract features movie by movie
# Read only coordinate columns. Preserve the same functions and definitions as the preview. No plots for individual tracks. Save feature and support tables, plus an explicit error log. The sample is never silently replaced if a track fails; failed extractions are reported and excluded from availability denominators.
# Separately test the five-lag DC-MSS diffusion estimator on segments with at least six detected positions; failures of this diagnostic do not exclude a trajectory.


# ===== [code cell 13] ============================================
segments = pd.read_parquet(segment_path)
segments = segments.loc[segments.track_id.isin(ids)&(segments.analysis=='All')].copy()
seg_groups = dict(tuple(segments.groupby('track_id',sort=False)))
F1, F2, F3, QC = {}, {}, {}, {}
errors = []
diagnostic_rows = []
diagnostic_errors = []

def five_lag_D(fr, xy, ignore_gaps=False):
    # Fixed exponent 1, intercept in log-MSD space, as in our three-track validation.
    # Require all five positive MSD values; this is a reproduction test, not a reliability criterion.
    vals=[]
    for k in range(1,6):
        v=xy[k:]-xy[:-k] if ignore_gaps else lag_vectors(fr,xy,k)
        if not len(v): return np.nan
        msd=np.mean(np.sum(v*v,axis=1))
        if not np.isfinite(msd) or msd<=0: return np.nan
        vals.append(np.log(msd/k))
    return np.exp(np.mean(vals))/4

def segment_D_diagnostic(tid,s,fr,xy,dt):
    out=[]
    for seg in s.itertuples():
        a,b=int(seg.start_idx)-1,int(seg.end_idx)
        ff,xx=fr[a:b],xy[a:b]
        original=num(seg.D)
        compressed=five_lag_D(ff,xx,True)
        aware=five_lag_D(ff,xx,False)
        out.append(dict(track_id=tid,seg_idx=seg.seg_idx,state=getattr(seg,STATE_COL),
                        dt=dt,n_points=len(ff),gap_fraction=1-len(ff)/(ff[-1]-ff[0]+1),
                        D_original=original,D_ignore_gaps_per_frame=compressed,D_frame_aware_per_frame=aware,
                        D_original_div_dt=original/dt,D_frame_aware_per_second=aware/dt,
                        relative_error_ignore_gaps=divide(compressed-original,original),
                        relative_error_frame_aware=divide(aware-original,original)))
    return out

start = time.perf_counter()
movie_groups = selected.groupby('movie_id',sort=False)
for i,(movie,group) in enumerate(movie_groups,1):
    path=ROOT/'spots'/f'{movie}.parquet'
    try:
        sp=pd.read_parquet(path,columns=['track_id','frame','time_s','x','y'])
        sp=sp[sp.track_id.isin(group.track_id)]
        sp_groups=dict(tuple(sp.groupby('track_id',sort=False)))
    except Exception as exc:
        errors.extend({'track_id':tid,'movie_id':movie,'error':repr(exc)} for tid in group.track_id)
        continue
    for _,tr in group.iterrows():
        tid=tr.track_id
        try:
            p,s,fr,xy,dt=validate_inputs(tr,sp_groups[tid],seg_groups[tid])
            f1,q1,msd=physical_features(fr,xy,dt)
            f2,q2=state_features(tr,s,fr,xy,dt)
            f3,q3,runs=temporal_features(tr,s,fr,xy,dt)
            q1['fit_min_lag_s']=msd.loc[(msd.lag_s<=min(MAX_MSD_LAG_S,q1['duration_s']/4)+1e-10)&(msd.n_pairs>=MIN_PAIRS)&(msd.msd_um2>0),'lag_s'].min()
            # Number of support-eligible lag values for higher moments; zero moments can still invalidate fits.
            q1['n_moment_support_lags']=int(((msd.lag_s<=min(MAX_MSD_LAG_S,q1['duration_s']/4)+1e-10)&(msd.n_pairs>=MIN_MOMENT_PAIRS)&(msd.msd_um2>0)).sum())
            F1[tid],F2[tid],F3[tid],QC[tid]=f1,f2,f3,{**q1,**q2,**q3}
            try:
                diagnostic_rows.extend(segment_D_diagnostic(tid,s,fr,xy,dt))
            except Exception as exc:
                diagnostic_errors.append({'track_id':tid,'error':repr(exc)})
        except Exception as exc:
            errors.append({'track_id':tid,'movie_id':movie,'error':repr(exc)})
    if i%10==0 or i==movie_groups.ngroups:
        print(f'{i}/{movie_groups.ngroups} movies | {len(F1):,}/{n:,} tracks complete | {len(errors)} failed | {time.perf_counter()-start:.1f} s')
error_log=pd.DataFrame(errors,columns=['track_id','movie_id','error'])
error_log.to_csv(OUTPUT/'extraction_errors.csv',index=False)
if not F1:
    raise RuntimeError('No successful extractions; see extraction_errors.csv')
ok_ids=[tid for tid in ids if tid in F1]
F1,F2,F3,QC=[pd.DataFrame.from_dict(x,orient='index').reindex(ok_ids).rename_axis('track_id') for x in (F1,F2,F3,QC)]
blocks={'F1':F1,'F2':F2,'F3':F3}
for name,df in {**blocks,'QC':QC}.items():
    df.to_parquet(OUTPUT/f'{name}.parquet')
D_segments=pd.DataFrame(diagnostic_rows)
D_segments.to_csv(OUTPUT/'segment_D_validation.csv',index=False)
pd.DataFrame(diagnostic_errors,columns=['track_id','error']).to_csv(OUTPUT/'segment_D_validation_errors.csv',index=False)
print('Feature counts:',{name:df.shape[1] for name,df in blocks.items()})
print(f'Successful: {len(ok_ids):,}; failed: {len(error_log):,}')
if errors:
    display(error_log.head(20))
    print('WARNING: summaries condition on successful extraction; investigate failures before interpreting.')
with open(OUTPUT/'screen_config.json','w') as f:
    json.dump(dict(population=POPULATION,n_sample=n,seed=SEED,state_col=STATE_COL,min_pairs=MIN_PAIRS,min_moment_pairs=MIN_MOMENT_PAIRS,max_msd_lag_s=MAX_MSD_LAG_S,min_fit_lags=MIN_FIT_LAGS,reference_lags_s=REFERENCE_LAGS_S,lag_rel_tol=LAG_REL_TOL,early_window_s=EARLY_WINDOW_S,min_corr_pairs=MIN_CORR_PAIRS,high_corr=HIGH_CORR),f,indent=2)


# ===== [markdown cell 14] ========================================
# ## 7. Overall availability and candidate tiers
# A numerical value is available only if finite. Categorical values are available if nonmissing. `NaN` and `inf` are counted separately. Availability tiers are provisional, not final inclusion rules: structural absence may make a feature useful only for a specific subset. Constant features are flagged separately. Original fractions are retained as supplied (not imputed).


# ===== [code cell 15] ============================================
X_raw=pd.concat([df.add_prefix(name+'__') for name,df in blocks.items()],axis=1)
assert X_raw.columns.is_unique
numeric_cols=X_raw.select_dtypes(include=['number','bool']).columns.tolist()
X=X_raw.copy()
X[numeric_cols]=X[numeric_cols].replace([np.inf,-np.inf],np.nan)
available=X.notna()
meta=selected.set_index('track_id').loc[ok_ids].copy()
meta['dominant_state']=F2['dominant_state']  # recomputed time occupancy, All reference
meta['duration_group']=pd.cut(QC.duration_s,[0,.5,1,2,5,10,20,np.inf],right=False)
meta['gap_group']=pd.cut(QC.gap_fraction,[-1e-9,.05,.10,.15,.2000001],include_lowest=True)
meta['frame_interval_ms']=QC.frame_interval_s.mul(1000).round().astype(int)
meta['condition']=meta[['cell_line','variant','virus_state']].fillna('na').astype(str).agg(' | '.join,axis=1)
meta['state_count_group']=np.where(F2.n_distinct_states==1,'single-state','multi-state')
rows=[]
for c in X:
    b,feature=c.split('__',1); v=X[c].dropna(); pct=100*len(v)/len(X)
    tier='core candidate' if pct>=95 else 'investigate' if pct>=80 else 'extended' if pct>=50 else 'specialized'
    rows.append(dict(block=b,feature=feature,key=c,dtype='numeric' if c in numeric_cols else 'categorical',N_available=len(v),N_missing=int(X_raw[c].isna().sum()),N_infinite=int((X_raw[c].notna()&X[c].isna()).sum()),Available_pct=pct,n_unique=v.nunique(),constant_or_empty=v.nunique()<=1,tier=tier))
availability=pd.DataFrame(rows).sort_values(['block','Available_pct','feature'],ascending=[True,False,True])
availability.to_csv(OUTPUT/'availability_overall.csv',index=False)
meta_export = meta.copy()

for col in meta_export.columns:
    dtype = meta_export[col].dtype

    if (
        isinstance(dtype, pd.IntervalDtype)
        or (
            isinstance(dtype, pd.CategoricalDtype)
            and isinstance(dtype.categories.dtype, pd.IntervalDtype)
        )
    ):
        print(f"Converting {col} to string")
        meta_export[col] = meta_export[col].astype("string")

meta_export.to_parquet(OUTPUT / "sample_metadata.parquet")
display(availability.groupby(['block','tier']).size().unstack(fill_value=0))
display(availability.groupby('block').agg(N_features=('key','size'),mean_available_pct=('Available_pct','mean'),constant_or_empty=('constant_or_empty','sum')).round(2))
display(availability[availability.Available_pct<95].round(2))
fig,ax=plt.subplots(figsize=(9,4))
for b,g in availability.groupby('block'):
    ax.hist(g.Available_pct,bins=np.linspace(0,100,21),alpha=.45,label=b)
ax.set(xlabel='Available trajectories [%]',ylabel='Number of features',title='Availability distribution by fingerprint'); ax.legend();plt.tight_layout();plt.show()

sample_status=selected[['track_id','well_id','movie_id','cell_line','variant','virus_state']].copy()
sample_status['extraction_success']=sample_status.track_id.isin(ok_ids)
sample_status.to_csv(OUTPUT/'sample_extraction_status.csv',index=False)
display(sample_status.groupby('well_id').extraction_success.agg(['size','sum','mean']))


# ===== [markdown cell 16] ========================================
# ## 8. Availability by state, duration, well, condition and sampling quality
# Export all results in long format, including subgroup sizes. Availability within a subgroup is conditional on successful extraction. A targeted heatmap shows the 20 least available features per block; set `GROUP_TO_PLOT` and `BLOCK_TO_PLOT` to explore other views.


# ===== [code cell 17] ============================================
group_columns=['dominant_state','duration_group','well_id','condition','gap_group','frame_interval_ms','in_land_analysis','state_count_group']
group_tables=[]
for col in group_columns:
    for label,group in meta.groupby(col,dropna=False,observed=True):
        a=available.loc[group.index]; count=a.sum(axis=0)
        t=pd.DataFrame({'key':a.columns,'N_available':count.to_numpy(),'N_group':len(a)})
        t['Available_pct']=100*t.N_available/t.N_group
        t['group_type']=col; t['group']=str(label)
        group_tables.append(t)
availability_by_group=pd.concat(group_tables,ignore_index=True).merge(availability[['key','block','feature']],on='key',validate='many_to_one')
availability_by_group.to_csv(OUTPUT/'availability_by_group.csv',index=False)
display(availability_by_group.groupby(['group_type','group'],sort=False).N_group.first().to_frame())

def plot_group_availability(group_type='dominant_state',block='F2',n_features=20):
    keys=availability.loc[availability.block.eq(block)].nsmallest(n_features,'Available_pct').key
    sub=availability_by_group[(availability_by_group.group_type==group_type)&availability_by_group.key.isin(keys)]
    mat=sub.pivot(index='feature',columns='group',values='Available_pct')
    fig,ax=plt.subplots(figsize=(max(8,.7*mat.shape[1]),max(4,.35*mat.shape[0])))
    im=ax.imshow(mat.to_numpy(),aspect='auto',vmin=0,vmax=100)
    ns=sub.groupby('group').N_group.first()
    ax.set_xticks(range(mat.shape[1]),[f'{g} (n={ns[g]})' for g in mat.columns],rotation=65,ha='right')
    ax.set_yticks(range(mat.shape[0]),mat.index)
    fig.colorbar(im,ax=ax,label='Available [%]');ax.set_title(f'{block}: availability by {group_type}');plt.tight_layout();plt.show()

plot_group_availability('dominant_state','F2')
plot_group_availability('duration_group','F1')
plot_group_availability('duration_group','F3')
plot_group_availability('well_id','F1')
plot_group_availability('condition','F3')


# ===== [markdown cell 18] ========================================
# ## 9. Why are features missing?
# Assign diagnostic reasons based on the actual support counters and feature definitions. These are **inferred reasons**, not a claim to reconstruct the original MATLAB processing. Each missing value receives one primary reason; residual cases remain `unresolved / degenerate / supplied value unavailable` rather than inventing an explanation. The original data are unchanged. 


# ===== [code cell 19] ============================================
import re
reason_rows=[]
for key in X.columns:
    b,f=key.split('__',1)
    missing=~available[key]
    if not missing.any(): continue
    reason=pd.Series('unresolved / degenerate / supplied value unavailable',index=X.index,dtype=object)
    # First matching reason wins.
    assigned=pd.Series(False,index=X.index)
    def mark(mask,label):
        use=missing & ~assigned & pd.Series(mask,index=X.index).fillna(False).astype(bool)
        reason.loc[use]=label; assigned.loc[use]=True
    mark(X_raw[key].notna() & missing,'non-finite numeric output')
    if b=='F1':
        match=re.fullmatch(r'(fitted_)?msd_(\d+)ms_um2',f)
        if match:
            target=int(match.group(2))/1000; label=f'{round(target*1000)}ms'
            if match.group(1):
                mark(QC.n_fit_lags<MIN_FIT_LAGS,'insufficient MSD fit lags')
                mark((target<QC.fit_min_lag_s)|(target>QC.fit_max_lag_s),'reference lag outside fitted range')
            else:
                mark((QC[f'msd_{label}_actual_lag_s']-target).abs()>LAG_REL_TOL*target,'sampling interval incompatible with reference lag')
                mark(QC[f'msd_{label}_pairs']<MIN_PAIRS,'insufficient lagged pairs')
        elif f in ['D_linear','D_alpha','alpha','mean_fit_msd_um2','msd_ratio_mean']:
            mark(QC.n_fit_lags<MIN_FIT_LAGS,'insufficient MSD fit lags')
            if f=='D_linear': mark(QC.msd_linear_slope<0,'negative linear MSD slope')
        elif f=='mss_slope' or f.startswith('moment_scaling_'):
            mark(QC.n_moment_support_lags<MIN_FIT_LAGS,'insufficient higher-moment lag support')
        elif f in ['step_skew','step_kurtosis_pearson','gaussianity_2d']:
            mark(QC.n_lag1_pairs<MIN_MOMENT_PAIRS,'insufficient pairs for higher moments')
        elif f.startswith(('turn_','backtracking_','displacement_autocorr_')):
            mark(QC.n_nonzero_angle_triplets<MIN_PAIRS,'insufficient nonzero consecutive triplets')
        elif f=='D_app_lag1' or f.startswith(('step_um_','apparent_speed_')):
            mark(QC.n_lag1_pairs<MIN_PAIRS,'insufficient adjacent displacement pairs')
        elif f=='trappedness_proxy_raw':
            mark(QC.n_lag1_pairs<MIN_PAIRS,'insufficient adjacent displacement pairs')
        elif f=='projected_position_kurtosis_pearson':
            mark(QC.n_spots<MIN_MOMENT_PAIRS,'insufficient positions for kurtosis')
    elif b=='F2':
        if f.startswith('original_frac_'):
            mark(missing,'missing original occupancy metadata (compare recomputed fraction)')
        s=next((s for s in STATES if f.startswith(s+'_')),None)
        if s:
            mark(QC[f'n_segments_{s}']==0,'state absent')
            if f in [f'{s}_D_app_lag1',f'{s}_step_median_um',f'{s}_speed_median_um_s']:
                mark(QC[f'{s}_n_adjacent_pairs']<MIN_PAIRS,'insufficient within-state adjacent pairs')
        if f in ['confined_radius_median_um','confined_radius_sd_um']:
            mark(QC.n_valid_confined_radii==0,'no valid positive supplied confinement radius')
            if f.endswith('_sd_um'): mark(QC.n_valid_confined_radii<2,'fewer than two valid radii')
        match=re.fullmatch(r'(global|immobile|confined|free|directed)_(D|mss_slope)_(sd|median|time_weighted_mean)',f)
        if match:
            s,p,stat=match.groups(); count=QC[f'{s}_{p}_n_valid']
            mark(count==0,'no finite supplied segment coefficient')
            if stat=='sd': mark(count<2,'fewer than two valid segment coefficients')
    else:
        if f in ['first_transition','transition_entropy','time_to_first_transition_s']:
            mark(F3.n_transitions==0,'no observed state transition')
        if f=='dwell_sd_s': mark(F3.n_state_runs<2,'fewer than two state runs')
        match=re.fullmatch(r'transition_(\w+)_to_(\w+)_conditional',f)
        if match:
            s=match.group(1)
            outgoing=F3[[f'transition_{s}_to_{t}_count' for t in STATES if t!=s]].sum(axis=1)
            mark(outgoing==0,'no outgoing transition from source state')
        for s in STATES:
            if f in [f'{s}_dwell_median_s',f'{s}_dwell_max_s']:
                mark(~QC[f'first_{s}_observed'],'state absent')
            if f==f'time_to_first_{s}_s':
                mark(~QC[f'first_{s}_observed'],'event not observed / censored')
        if f in ['time_to_first_release_from_immobile_s','max_excursion_before_immobile_um']:
            mark(~QC.first_immobile_observed,'immobile state absent')
            if f.startswith('time_to'): mark(~QC.release_from_immobile_observed,'release not observed / censored')
        if f.startswith(('early_','late_')):
            if f.startswith(('late_minus_early_','late_over_early_')):
                mark(~QC.early_late_nonoverlap,'insufficient duration for nonoverlapping early/late windows')
                if f.endswith('_D'):
                    mark((QC.early_n_pairs<MIN_PAIRS)|(QC.late_n_pairs<MIN_PAIRS),'insufficient early/late adjacent pairs')
                    if f=='late_over_early_D': mark(F3.early_D_app==0,'zero early D denominator')
            else:
                side=f.split('_')[0]
                mark(~QC[f'{side}_window_full'],'trajectory shorter than observation window')
                if f.endswith('D_app'): mark(QC[f'{side}_n_pairs']<MIN_PAIRS,'insufficient window adjacent pairs')
        if f=='local_D_sd': mark(QC.n_local_D_windows<2,'fewer than two valid local D windows')
        if f=='local_D_slope_per_s': mark(QC.n_local_D_windows<3,'fewer than three valid local D windows')
    reason_rows.append(pd.DataFrame({'track_id':X.index[missing], 'key':key,'reason':reason.loc[missing].to_numpy()}))
missing_reasons=pd.concat(reason_rows,ignore_index=True) if reason_rows else pd.DataFrame(columns=['track_id','key','reason'])
assert len(missing_reasons)==int((~available).sum().sum())
missing_reasons.to_parquet(OUTPUT/'missing_reasons.parquet',index=False)
reason_summary=missing_reasons.groupby(['key','reason']).size().rename('N_missing').reset_index().merge(availability[['key','block','feature']],on='key')
reason_summary.to_csv(OUTPUT/'missing_reason_summary.csv',index=False)
display(reason_summary.groupby(['block','reason']).N_missing.sum().unstack(fill_value=0).T)
print('Most common unresolved features:')
display(reason_summary[reason_summary.reason.str.startswith('unresolved')].sort_values('N_missing',ascending=False).head(30))


# ===== [markdown cell 20] ========================================
# ## 10. Correlation and redundancy screening
# Spearman correlations on jointly available values; no imputation. Report the number of pairs behind every coefficient. Constant/empty columns and categorical labels are excluded from numerical correlations. With structural missingness, correlations may describe only a selected subset; a high correlation is a review flag, not an automatic deletion rule. 


# ===== [code cell 21] ============================================
eligible=availability.loc[(availability.dtype=='numeric')&(~availability.constant_or_empty)&(availability.N_available>=MIN_CORR_PAIRS),'key'].tolist()
Y=X[eligible].astype(float)
mask=Y.notna().to_numpy(dtype=np.int32)
N_pair=pd.DataFrame(mask.T@mask,index=eligible,columns=eligible)
rho=Y.corr(method='spearman',min_periods=MIN_CORR_PAIRS)
rho.to_csv(OUTPUT/'spearman_rho.csv');N_pair.to_csv(OUTPUT/'spearman_n_pairs.csv')
upper=np.triu(np.ones(rho.shape,dtype=bool),1)
ri,ci=np.where(upper & (rho.abs().to_numpy()>=HIGH_CORR))
high_pairs=pd.DataFrame({'feature_1':rho.index[ri],'feature_2':rho.columns[ci],'rho':rho.to_numpy()[ri,ci],'N_pairs':N_pair.to_numpy()[ri,ci]})
high_pairs['abs_rho']=high_pairs.rho.abs()
high_pairs=high_pairs.sort_values('abs_rho',ascending=False)
high_pairs.to_csv(OUTPUT/'high_correlation_pairs.csv',index=False)
display(high_pairs.head(60))

def plot_corr(keys,title):
    if len(keys)<2: return
    r=rho.loc[keys,keys]
    fig,ax=plt.subplots(figsize=(max(8,len(keys)*.31),max(7,len(keys)*.31)))
    im=ax.imshow(r.to_numpy(),cmap='coolwarm',vmin=-1,vmax=1)
    labels=[k.split('__',1)[-1] for k in keys]
    ax.set_xticks(range(len(keys)),labels,rotation=90,fontsize=7);ax.set_yticks(range(len(keys)),labels,fontsize=7)
    fig.colorbar(im,ax=ax,label='Spearman rho');ax.set_title(title);plt.tight_layout();plt.show()
for b in blocks:
    keys=availability.loc[(availability.block==b)&(availability.Available_pct>=95)&availability.key.isin(eligible),'key'].tolist()
    plot_corr(keys,f'{b}: numeric features available for ≥95% of sample')


# ===== [markdown cell 22] ========================================
# ## 11. Technical confounding
# Investigate feature associations with observation duration, spot count, gap fraction, sampling interval and valid pairs. These are QC diagnostics, not clustering features. Correlation does not identify causality; movie and biological condition can be confounded. 


# ===== [code cell 23] ============================================
qc_vars=['duration_s','n_spots','gap_fraction','frame_interval_s','n_lag1_pairs','n_valid_triplets']
qtech=QC[qc_vars].astype(float)
# Local-gap quality metrics may be present in the cleaned metadata.
for c in ['max_local_gap_density','bad_window_fraction','max_consec_missing']:
    if c in meta: qtech[c]=pd.to_numeric(meta[c],errors='coerce')
qtech=qtech.replace([np.inf,-np.inf],np.nan)
conf=[]
for k in eligible:
    for c in qtech:
        pair=pd.concat([X[k],qtech[c]],axis=1).dropna()
        r=pair.iloc[:,0].corr(pair.iloc[:,1],method='spearman') if len(pair)>=MIN_CORR_PAIRS and pair.nunique().min()>1 else np.nan
        conf.append((k,c,len(pair),r))
confounding=pd.DataFrame(conf,columns=['key','qc_variable','N_pairs','rho'])
confounding['abs_rho']=confounding.rho.abs()
confounding=confounding.sort_values('abs_rho',ascending=False)
confounding.to_csv(OUTPUT/'feature_qc_correlations.csv',index=False)
display(confounding.head(50))
for b in blocks:
    keys=availability.loc[(availability.block==b)&(availability.Available_pct>=95)&availability.key.isin(eligible),'key'].tolist()
    if not keys: continue
    t=confounding[confounding.key.isin(keys)].pivot(index='key',columns='qc_variable',values='rho')
    fig,ax=plt.subplots(figsize=(9,max(4,.27*len(t))))
    im=ax.imshow(t.to_numpy(),aspect='auto',cmap='coolwarm',vmin=-1,vmax=1)
    ax.set_yticks(range(len(t)),[k.split('__',1)[-1] for k in t.index],fontsize=8);ax.set_xticks(range(len(t.columns)),t.columns,rotation=45,ha='right')
    ax.set_title(f'{b}: correlations with QC variables');fig.colorbar(im,ax=ax,label='Spearman rho');plt.tight_layout();plt.show()


# ===== [markdown cell 24] ========================================
# ## 12. Separate diffusion-unit and gap-handling diagnostic (no correction)
# The first three tracks reproduced original D using integer detection-index lags and a fixed-slope log fit. Test that result on sampled original segments. Agreement is assessed only for positive original D and finite reproductions, with support denominators shown. Very short segments or different original fitting rules may not reproduce. The conversion and frame-aware estimates are saved separately; do not use raw supplied D as a physical per-second coefficient until validated. Correcting D does not validate or correct state labels.


# ===== [code cell 25] ============================================
dcheck=pd.DataFrame({'D_original':F2.global_D_median,'D_app':F1.D_app_lag1,'D_linear':F1.D_linear,'dt':QC.frame_interval_s,'gap_fraction':QC.gap_fraction,'n_segments':QC.n_segments_global,'frame_interval_ms':meta.frame_interval_ms,'state':meta.dominant_state})
dcheck=dcheck[(dcheck.n_segments==1)&(dcheck.D_original>0)].copy()
dcheck['D_original_div_dt']=dcheck.D_original/dcheck.dt
dcheck['app_to_original']=dcheck.D_app/dcheck.D_original
dcheck['linear_to_original']=dcheck.D_linear/dcheck.D_original
dcheck['app_to_proposed_conversion']=dcheck.D_app/dcheck.D_original_div_dt
dcheck['linear_to_proposed_conversion']=dcheck.D_linear/dcheck.D_original_div_dt
dcheck['gap_status']=np.where(dcheck.gap_fraction.abs()<1e-10,'gap-free','with gaps')
dcheck=dcheck.replace([np.inf,-np.inf],np.nan)
dcheck.to_csv(OUTPUT/'diffusion_unit_diagnostic.csv')
cols=['app_to_original','linear_to_original','app_to_proposed_conversion','linear_to_proposed_conversion']
display(dcheck.groupby(['frame_interval_ms','gap_status','state'])[cols].agg(['count','median']).round(3))

if not D_segments.empty:
    ds=D_segments.copy()
    ds['frame_interval_ms']=(1000*ds.dt).round().astype(int)
    ds['gap_status']=np.where(ds.gap_fraction.abs()<1e-10,'gap-free','with gaps')
    ds['testable']=(ds.D_original>0)&np.isfinite(ds.D_ignore_gaps_per_frame)
    ds['match_ignore_gaps']=np.where(ds.testable,np.isclose(ds.D_original,ds.D_ignore_gaps_per_frame,rtol=1e-5,atol=1e-12),np.nan)
    ds['match_frame_aware']=np.where((ds.D_original>0)&np.isfinite(ds.D_frame_aware_per_frame),np.isclose(ds.D_original,ds.D_frame_aware_per_frame,rtol=1e-5,atol=1e-12),np.nan)
    ds['gap_aware_relative_change']=np.where(ds.D_ignore_gaps_per_frame>0,ds.D_frame_aware_per_frame/ds.D_ignore_gaps_per_frame-1,np.nan)
    ds['abs_gap_ignorant_error']=ds.relative_error_ignore_gaps.abs()
    dsummary=ds.groupby(['state','frame_interval_ms','gap_status']).agg(N_segments=('seg_idx','size'),N_testable=('testable','sum'),N_frame_aware_testable=('match_frame_aware','count'),match_ignore_gaps_pct=('match_ignore_gaps',lambda x:100*x.mean()),match_frame_aware_pct=('match_frame_aware',lambda x:100*x.mean()),median_abs_error=('abs_gap_ignorant_error','median'),median_gap_aware_relative_change=('gap_aware_relative_change','median'))
    dsummary.to_csv(OUTPUT/'segment_D_validation_summary.csv')
    display(dsummary.round(4))


# ===== [markdown cell 26] ========================================
# ## 13. Review catalogue (no feature selection performed)
# Availability alone is not enough. Review constancy, redundancy, technical associations, physical meaning, and unresolved unit or estimator questions. A feature that is sparse because a state is absent may remain valuable for within-state analysis. No features or trajectories are removed here.


# ===== [code cell 27] ============================================
review=availability.copy()
counts_corr=pd.concat([high_pairs.feature_1,high_pairs.feature_2]).value_counts()
review['N_high_corr_partners']=review.key.map(counts_corr).fillna(0).astype(int)
maxqc=confounding.groupby('key').abs_rho.max()
review['max_abs_qc_rho']=review.key.map(maxqc)
review['review_note']=np.select([review.constant_or_empty,review.Available_pct<50,review.Available_pct<80,review.Available_pct<95],['constant/empty in sample','specialized: inspect structural missingness','extended: inspect missingness','investigate missingness'],default='core availability candidate; validate reliability')
review['unit_review_required']=review.feature.str.contains(r'^(?:global|immobile|confined|free|directed)_(?:D_(?:median|time_weighted_mean|sd)|gen_D_moment)',regex=True)
review.to_csv(OUTPUT/'feature_review_catalogue.csv',index=False)
display(review[['block','feature','Available_pct','n_unique','N_high_corr_partners','max_abs_qc_rho','review_note']].sort_values(['block','Available_pct'],ascending=[True,False]).head(80))
print('Saved screening results to:', OUTPUT.resolve())


# ===== [code cell 28] ============================================
bad_hull_ids = F1.index[
    F1["hull_perimeter_um"].isna()
]

print("N problematic tracks:", len(bad_hull_ids))

display(F1.loc[bad_hull_ids, [
    "hull_area_um2",
    "bbox_x_um",
    "bbox_y_um",
    "max_pairwise_distance_um",
    "radius_gyration_um",
    "asymmetry_wagner"
]])


# ===== [code cell 29] ============================================
mask = (
    F1["hull_perimeter_um"].isna()
    & (F1["hull_area_um2"] == 0)
    & (
        (F1["bbox_x_um"] == 0)
        | (F1["bbox_y_um"] == 0)
    )
)

F1.loc[mask, "hull_perimeter_um"] = (
    2 * F1.loc[mask, "max_pairwise_distance_um"]
)

print("Corrected trajectories:", mask.sum())
print("Remaining NaN:", F1["hull_perimeter_um"].isna().sum())


# ===== [code cell 30] ============================================
