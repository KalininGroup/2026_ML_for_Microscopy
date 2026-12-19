"""Code cells extracted from viral_fingerprint_preview.ipynb (read-only copy)."""


# ===== [markdown cell 0] ========================================
# # Viral motion fingerprint — first three cleaned trajectories
# Exploratory feature extraction only. No scaling, imputation, feature selection or clustering. Each block returns one row per track; tables are displayed transposed for inspection. Defaults to the landing population in the screenshot, with **All** segmentation. Switch to `all` for Dataset A. Raw coordinates are never interpolated. These are candidate definitions, not a validated reproduction of the original DC-MSS estimator or of the published fingerprints.
# 
# References: [Pinholt et al. (2021)](https://doi.org/10.1073/pnas.2104624118), [Wagner et al. (2017)](https://doi.org/10.1371/journal.pone.0170165). Published shape descriptors are adapted to the observed polyline where noted; MSD fits and support thresholds are our provisional choices.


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
POPULATION = "landing"   # "all" or "landing"
N_TEST = 3
TRACK_IDS = None        # or a list of specific track IDs
STATE_COL = "class_final"  # alternative: "class_dcmss"
STATES = ["immobile", "confined", "free", "directed"]
MIN_PAIRS = 8           # exploratory support for a short-lag estimate
MIN_MOMENT_PAIRS = 20   # higher moments are noisier
MAX_MSD_LAG_S = 0.20    # common physical fitting horizon; also <= duration/4
MIN_FIT_LAGS = 3
REFERENCE_LAGS_S = [0.05, 0.10, 0.20]
LAG_REL_TOL = 0.15     # nearest frame lag only if close enough; no interpolation
EARLY_WINDOW_S = 0.5   # fixed physical window, require full coverage in time

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:.6g}")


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
# ## 5. Load and run only the first three trajectories
# No sorting of the track table: `head(3)` takes the first three rows as stored. Load only selected movies' spot files, not the entire 20-million-position dataset.


# ===== [code cell 11] ============================================
folder=ROOT/'datasets'/POPULATION
track_path=folder/'tracks.parquet'
segment_path=folder/('segments_all.parquet' if POPULATION=='landing' else 'segments.parquet')
if not track_path.exists():
    raise FileNotFoundError(f'Edit ROOT in cell 1. Missing: {track_path}')
tracks=pd.read_parquet(track_path)
selected=tracks.head(N_TEST).copy() if TRACK_IDS is None else tracks.set_index('track_id').loc[TRACK_IDS].reset_index()
ids=selected.track_id.tolist()
segments=pd.read_parquet(segment_path)
segments=segments[segments.track_id.isin(ids)&(segments.analysis=='All')].copy()
spot_parts=[]
for movie in selected.movie_id.unique():
    path=ROOT/'spots'/f'{movie}.parquet'
    sp=pd.read_parquet(path,columns=['track_id','frame','time_s','x','y'])
    spot_parts.append(sp[sp.track_id.isin(ids)])
spots=pd.concat(spot_parts,ignore_index=True)
print(f'Population: {POPULATION} | reference: All/{STATE_COL} | testing {len(ids)} of {len(tracks):,} tracks')
meta_cols=['track_id','movie_id','cell_line','variant','virus_state','n_spots','duration_s','gap_fraction','in_land_analysis']
display(selected[[c for c in meta_cols if c in selected]].set_index('track_id'))


# ===== [code cell 12] ============================================
F1={}; F2={}; F3={}; QC={}; detail={}
for _,tr in selected.iterrows():
    tid=tr.track_id
    sp,sg,fr,xy,dt=validate_inputs(tr,spots[spots.track_id==tid],segments[segments.track_id==tid])
    F1[tid],q1,msd=physical_features(fr,xy,dt)
    F2[tid],q2=state_features(tr,sg,fr,xy,dt)
    F3[tid],q3,runs=temporal_features(tr,sg,fr,xy,dt)
    QC[tid]={**q1,**q2,**q3}
    detail[tid]={'spots':sp,'segments':sg,'msd':msd,'runs':runs,'dt':dt}

F1=pd.DataFrame.from_dict(F1,orient='index'); F2=pd.DataFrame.from_dict(F2,orient='index'); F3=pd.DataFrame.from_dict(F3,orient='index'); QC=pd.DataFrame.from_dict(QC,orient='index')
for df in [F1,F2,F3,QC]: df.index.name='track_id'
# Start with a compact preview before inspecting the full catalogue.
core1=['D_app_lag1','D_linear','alpha','D_alpha','msd_100ms_um2','step_um_median','radius_gyration_um','net_displacement_um','straightness_observed','asymmetry_wagner','gaussianity_2d','turn_mean_cos']
core2=[f'time_frac_{s}' for s in STATES]+['global_D_median','global_D_time_weighted_mean','confined_radius_median_um','n_distinct_states','occupancy_entropy']
core3=['first_state','final_state','n_state_runs','n_transitions','switching_rate_per_s','dwell_median_s','early_D_app','late_D_app','late_minus_early_D']
print('Compact feature preview:')
display(pd.concat([F1[core1].add_prefix('F1 / '),F2[core2].add_prefix('F2 / '),F3[core3].add_prefix('F3 / ')],axis=1).T)
# F1/F2/F3 are candidate tables, QC is NOT an input feature block.
for name,df in [('F1 physical',F1),('F2 state',F2),('F3 temporal',F3),('QC/support',QC)]:
    print(f'{name}: {df.shape[1]} columns | missing per track: {df.isna().sum(axis=1).to_dict()}')
    display(df.T)


# ===== [markdown cell 13] ========================================
# ## 6. Inspect the trajectories, state runs and MSD
# Grey dashed lines mark gaps; they are visualization only. State-run rectangles span elapsed time including gaps. This makes it easier to understand surprising feature values.


# ===== [code cell 14] ============================================
colors={'immobile':'tab:gray','confined':'tab:green','free':'tab:blue','directed':'tab:orange'}
for tid in ids:
    d=detail[tid]; sp=d['spots']; sg=d['segments']; msd=d['msd']; runs=d['runs']
    print(tid)
    display(sg[[c for c in ['seg_idx','start_frame','end_frame','n_points','class_dcmss','class_final','D','conf_radius','mss_slope','duration_s','segment_gap_fraction'] if c in sg]])
    display(runs)
    fig,ax=plt.subplots(figsize=(5,5))
    x=sp.x.to_numpy(); y=sp.y.to_numpy(); frames=sp.frame.to_numpy()
    for s in sg.itertuples():
        a,b=int(s.start_idx)-1,int(s.end_idx); color=colors[getattr(s,STATE_COL)]
        ax.scatter(x[a:b],y[a:b],s=12,color=color,label=getattr(s,STATE_COL))
        for i in range(a,b-1):
            contiguous=frames[i+1]-frames[i]==1
            ax.plot(x[i:i+2],y[i:i+2],color=color if contiguous else '0.6',ls='-' if contiguous else '--',lw=1)
    ax.scatter(x[0],y[0],marker='o',facecolors='none',edgecolors='black',s=85,label='Start')
    ax.scatter(x[-1],y[-1],marker='x',color='black',s=60,label='End')
    h,l=ax.get_legend_handles_labels(); unique=dict(zip(l,h)); ax.legend(unique.values(),unique.keys())
    ax.set_aspect('equal'); ax.set(xlabel='x [µm]',ylabel='y [µm]',title=tid); plt.show()
    fig,ax=plt.subplots(figsize=(6,3))
    for r in runs.itertuples(): ax.axvspan(r.start_s,r.end_s,color=colors[r.state],alpha=.65)
    ax.scatter(sp.time_s-sp.time_s.iloc[0],np.full(len(sp),.5),s=7,color='black')
    ax.set(xlabel='Time since first detection [s]',yticks=[],title='State runs and observed frames'); plt.show()
    fig,ax=plt.subplots(figsize=(5,3.5))
    ax.plot(msd.lag_s,msd.msd_um2,'o-',label='Observed MSD')
    a=F1.loc[tid,'alpha']; c=F1.loc[tid,'D_alpha']; lim=QC.loc[tid,'fit_max_lag_s']
    if np.isfinite(a) and np.isfinite(lim):
        lag=np.linspace(d['dt'],lim,80); ax.plot(lag,4*c*lag**a,'--',label=f'Power fit α={a:.3g}')
    ax.set(xlabel='Lag [s]',ylabel='MSD [µm²]',title='Frame-aware MSD'); ax.legend(); plt.show()
    display(msd)


# ===== [markdown cell 15] ========================================
# ## 7. Missing-value diagnostics
# An absent state is a structural missing value for its physical descriptors, not a zero D. A no-transition trajectory has zero transitions, but undefined conditional transition probabilities. Insufficient pair counts, unavailable fits, and single-segment variability can also produce NaN. Original track occupancy NaNs are shown as supplied; the independently recomputed time/interval occupancies are the intended exploratory inputs. Do not impute any values yet.


# ===== [code cell 16] ============================================
for name,df in [('F1',F1),('F2',F2),('F3',F3)]:
    print(name, '— features missing in at least one test track')
    missing=df.loc[:,df.isna().any(axis=0)].T
    if missing.empty: print('None')
    else: display(missing)

# Optional: save only these test outputs, not the entire dataset.
# output=ROOT/'feature_preview'; output.mkdir(exist_ok=True)
# for name,df in [('F1',F1),('F2',F2),('F3',F3),('QC',QC)]:
#     df.to_csv(output/f'{name}_first3.csv')


# ===== [code cell 17] ============================================
cols = [
    "n_spots",
    "duration_s",
    "frame_interval_s",
    "gap_fraction",
    "n_fit_lags",
    "fit_max_lag_s",
    "msd_50ms_actual_lag_s",
    "msd_50ms_pairs",
    "msd_200ms_actual_lag_s",
    "msd_200ms_pairs"
]

display(QC[cols].T)


# ===== [code cell 18] ============================================
display(
    QC[
        [
            "n_segments_global",
            "n_segments_immobile",
            "n_segments_confined",
            "n_segments_free",
            "n_segments_directed",
            "global_D_n_valid",
            "global_mss_slope_n_valid"
        ]
    ].T
)


# ===== [code cell 19] ============================================
display(
    QC[
        [
            "duration_s",
            "n_local_D_windows",
            "early_n_pairs",
            "late_n_pairs",
            "early_window_full",
            "late_window_full",
            "early_late_nonoverlap"
        ]
    ].T
)


# ===== [code cell 20] ============================================
groups = {}

def sample_tracks(df, n=3):
    return df.sample(
        n=min(n, len(df)),
        random_state=42
    )["track_id"].tolist()

# Select trajectories dominated by each motion state
for state in STATES:

    sub = tracks[
        tracks[f"frac_{state}"] >= 0.90
    ]

    groups[state] = sample_tracks(sub)

# Multiple segments
groups["multi_segment"] = sample_tracks(
    tracks[tracks["n_segments_all"] >= 4]
)

# Long trajectories
groups["long"] = sample_tracks(
    tracks[tracks["duration_s"] >= 20]
)

# High gap fraction
groups["high_gap"] = sample_tracks(
    tracks[tracks["gap_fraction"].between(0.15, 0.20)]
)

# Combine and remove duplicate IDs
TRACK_IDS = list(dict.fromkeys(
    tid
    for group in groups.values()
    for tid in group
))

for name, group in groups.items():
    print(name, len(group), group)

print("\nTotal selected tracks:", len(TRACK_IDS))


# ===== [code cell 21] ============================================
availability = []

for name, df in [
    ("F1", F1),
    ("F2", F2),
    ("F3", F3)
]:
    summary = pd.DataFrame({
        "fingerprint": name,
        "feature": df.columns,
        "N_available": df.notna().sum().values,
        "N_missing": df.isna().sum().values,
        "Available_pct": 100 * df.notna().mean().values
    })

    availability.append(summary)

availability = pd.concat(
    availability,
    ignore_index=True
)

display(
    availability.sort_values(
        ["fingerprint", "Available_pct"]
    ).round(2)
)


# ===== [code cell 22] ============================================
features_to_check = [
    "D_app_lag1",
    "D_linear",
    "D_alpha",
    "alpha",
    "msd_100ms_um2",
    "fitted_msd_100ms_um2",
    "mss_slope",
    "step_um_mean",
    "step_um_median",
    "step_um_sd",
    "gaussianity_2d",
    "net_displacement_um",
    "path_observed_um",
    "radius_gyration_um",
    "max_pairwise_distance_um",
    "straightness_observed",
    "efficiency_observed",
    "asymmetry_wagner",
    "fractal_dimension_observed",
    "trappedness_proxy_raw",
    "turn_mean_cos",
    "backtracking_fraction"
]

display(F1[features_to_check].T)


# ===== [code cell 23] ============================================
D_comparison = pd.concat(
    [
        F1[[
            "D_app_lag1",
            "D_linear",
            "D_alpha",
            "alpha",
            "mss_slope"
        ]],
        F2[[
            "global_D_median",
            "global_mss_slope_median"
        ]]
    ],
    axis=1
)

D_comparison["D_linear_to_original"] = (
    D_comparison["D_linear"] /
    D_comparison["global_D_median"]
)

D_comparison["D_app_to_original"] = (
    D_comparison["D_app_lag1"] /
    D_comparison["global_D_median"]
)

display(D_comparison.T)


# ===== [code cell 24] ============================================
def dcmss_D_from_msd(msd):

    sub = msd[
        (msd["lag_frames"].between(1, 5)) &
        (msd["msd_um2"] > 0)
    ].copy()

    if len(sub) < 2:
        return np.nan

    k = sub["lag_frames"].to_numpy()
    y = sub["msd_um2"].to_numpy()

    return np.exp(
        np.mean(np.log(y) - np.log(k))
    ) / 4
    


# ===== [code cell 25] ============================================
results = []

for tid in ids:

    dt = detail[tid]["dt"]
    msd = detail[tid]["msd"]

    D_original = F2.loc[tid, "global_D_median"]

    D_reproduced = dcmss_D_from_msd(msd)

    results.append({
        "track_id": tid,
        "frame_interval_s": dt,
        "gap_fraction": QC.loc[tid, "gap_fraction"],

        "D_original": D_original,
        "D_reproduced_per_frame": D_reproduced,

        "D_original_div_dt": D_original / dt,
        "D_reproduced_per_second": D_reproduced / dt,

        "D_app": F1.loc[tid, "D_app_lag1"],
        "D_linear": F1.loc[tid, "D_linear"],

        "relative_difference_pct":
            100 * (D_reproduced - D_original) / D_original
    })

D_validation = pd.DataFrame(results).set_index("track_id")

display(D_validation.T)


# ===== [code cell 26] ============================================
def msd_ignore_gaps(xy, max_lag=5):

    records = []

    for k in range(1, max_lag + 1):

        delta = xy[k:] - xy[:-k]

        msd = np.mean(
            np.sum(delta**2, axis=1)
        )

        records.append({
            "lag_frames": k,
            "msd_um2": msd
        })

    return pd.DataFrame(records)


# ===== [code cell 27] ============================================
results = []

for tid in ids:

    xy = detail[tid]["spots"][["x", "y"]].to_numpy()

    D_frame_aware = dcmss_D_from_msd(
        detail[tid]["msd"]
    )

    D_ignore_gaps = dcmss_D_from_msd(
        msd_ignore_gaps(xy)
    )

    results.append({
        "track_id": tid,
        "gap_fraction": QC.loc[tid, "gap_fraction"],
        "D_original": F2.loc[tid, "global_D_median"],
        "D_frame_aware": D_frame_aware,
        "D_ignore_gaps": D_ignore_gaps
    })

display(
    pd.DataFrame(results)
    .set_index("track_id")
    .T
)


# ===== [code cell 28] ============================================
