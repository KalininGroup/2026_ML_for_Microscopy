"""Code cells extracted from viral_fingerprint_reliability.ipynb (read-only copy)."""


# ===== [markdown cell 0] ========================================
# # Viral motion fingerprint — corrections and reliability experiments
# Run after the 5,000-track screening notebook. This notebook is self-contained: the original feature functions are copied below unchanged. The original screening outputs are read, not overwritten. No clustering, imputation, or automatic feature exclusion.
# 
# **Part A:** add corrected geometry, bounded direction correlation, common-time MSD interpolation, nonnegative-alpha alternative, segment D corrections and relative-window temporal descriptors to the exact previous sample.
# 
# **Part B:** independently choose gap-free, single-original-segment reference tracks from the cleaned population, with state/length coverage. Artificially delete interior detections (keep endpoints); or take shorter contiguous windows. Evaluate paired changes in coordinate-based F1 and coordinate-only temporal features. Original state labels are used only for stratification; no DC-MSS resegmentation is performed. These experiments estimate sensitivity to observation, not absolute accuracy or biological ground truth. Truncation may reveal genuine within-track variation, even for single-state tracks.
# 
# Start with the default pilot, inspect output and then increase sample sizes/repetitions. All thresholds are configurable and exploratory.


# ===== [code cell 1] ============================================
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from scipy.stats import kurtosis, skew
from IPython.display import display
import time, json, warnings

ROOT = Path.cwd() / "cleaned_data"  # EDIT if necessary
ROOT = Path(r"C:\PROJECT_ROOT\cleaned_data")
POPULATION = "all"
SCREEN = ROOT / "feature_screen_all_5000_42"  # previous run
OUTPUT = ROOT / "feature_corrections_reliability_v1"
OUTPUT.mkdir(parents=True, exist_ok=True)
SEED = 42
STATE_COL = "class_final"
STATES = ["immobile", "confined", "free", "directed"]
MIN_PAIRS = 8
MIN_MOMENT_PAIRS = 20
MAX_MSD_LAG_S = .20
MIN_FIT_LAGS = 3
REFERENCE_LAGS_S = [.05,.10,.20]
LAG_REL_TOL = .15
EARLY_WINDOW_S = .5
# Pilot settings; reference tracks selected independently of the previous 5k.
GAP_PER_STRATUM = 12  # max per state x length band (up to 192 references)
GAP_MAX_REFERENCE_SPOTS = 200
GAP_LEVELS = [.05,.10,.15,.20]
GAP_PATTERNS = ["isolated", "bursts_2_to_4"]
LENGTH_REFERENCE_SPOTS = [100,200]
LENGTH_TARGET_SPOTS = [20,30,50,75,100,150]
LENGTH_PER_STATE = 15  # max per state x reference length (up to 120 references)
N_REPEATS = 10
RUN_CORRECTIONS = True
RUN_GAPS = True
RUN_LENGTH = True
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 80)


# ===== [markdown cell 2] ========================================
# ## 1. Original helpers and extraction functions (unchanged from screening)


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


# ===== [code cell 4] ============================================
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


# ===== [code cell 5] ============================================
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


# ===== [code cell 6] ============================================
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


# ===== [markdown cell 7] ========================================
# ## 2. New and corrected coordinate descriptors
# The original values remain available. A degenerate hull is assigned the limiting perimeter 2 × diameter only if the points are rank ≤1; other hull failures stay undefined. The new vector correlation uses the same paired vectors in numerator and denominator (including zero displacements when the denominator is positive). The nonnegative-alpha fit is a separate constrained log-linear fit, not a replacement of the empirical slope. MSD interpolation is linear in MSD versus lag, only between two supported observed lags, without coordinate interpolation or extrapolation. The original fitted 200 ms descriptor stays unchanged. The finite-sample fractal index is renamed for interpretation, not clipped; trappedness stays in the raw tables but is not a recommended core descriptor.


# ===== [code cell 8] ============================================
def exact_lag_interpolated_msd(fr, xy, dt, t):
    z=t/dt
    lo,hi=int(np.floor(z+1e-10)),int(np.ceil(z-1e-10))
    if lo<1: return np.nan  # no invented MSD at lag zero
    values=[]
    for k in sorted(set([lo,hi])):
        v=lag_vectors(fr,xy,k)
        if len(v)<MIN_PAIRS: return np.nan
        values.append((k*dt,np.mean(np.sum(v*v,axis=1))))
    if len(values)==1: return values[0][1]
    return np.interp(t,[v[0] for v in values],[v[1] for v in values])

def five_lag_D(fr,xy,ignore_gaps=False,min_pairs=MIN_PAIRS):
    # DC-MSS-style fixed slope, all five lags required; in coordinate units²/frame.
    vals=[]
    for k in range(1,6):
        v=xy[k:]-xy[:-k] if ignore_gaps else lag_vectors(fr,xy,k)
        if len(v)<min_pairs: return np.nan
        y=np.mean(np.sum(v*v,axis=1))
        if not np.isfinite(y) or y<=0: return np.nan
        vals.append(np.log(y/k))
    return np.exp(np.mean(vals))/4

def coordinate_additions(fr,xy,dt,f,q,msd):
    out={}; support={}
    rank=np.linalg.matrix_rank(xy-xy[0])
    support['hull_rank']=rank
    support['hull_degenerate']=rank<2
    out['hull_perimeter_corrected_um']=(2*f['max_pairwise_distance_um'] if rank<2 else f['hull_perimeter_um'])
    out['hull_area_corrected_um2']=0. if rank<2 else (f['hull_area_um2'] if np.isfinite(f['hull_perimeter_um']) else np.nan)
    v=np.diff(xy,axis=0); adj=np.diff(fr)==1
    a,b=v[:-1][adj[:-1]&adj[1:]],v[1:][adj[:-1]&adj[1:]]
    den=np.sqrt(np.sum(a*a)*np.sum(b*b))
    out['displacement_autocorr_normalized']=float(np.clip(np.sum(a*b)/den,-1,1)) if len(a)>=MIN_PAIRS and den>0 else np.nan
    support['n_autocorr_pairs']=len(a)
    fit=msd[(msd.lag_s<=min(MAX_MSD_LAG_S,q['duration_s']/4)+1e-10)&(msd.n_pairs>=MIN_PAIRS)&(msd.msd_um2>0)]
    out['alpha_nonnegative']=np.nan; out['D_alpha_nonnegative']=np.nan
    out['fitted_nonnegative_msd_100ms_um2']=np.nan
    if len(fit)>=MIN_FIT_LAGS and np.isfinite(f['alpha']):
        a=max(0.,f['alpha']); lx=np.log(fit.lag_s); ly=np.log(fit.msd_um2)
        intercept=np.mean(ly-a*lx)
        out['alpha_nonnegative']=a; out['D_alpha_nonnegative']=np.exp(intercept)/4
        if fit.lag_s.min()<=.1<=fit.lag_s.max(): out['fitted_nonnegative_msd_100ms_um2']=np.exp(intercept)*.1**a
    for t in REFERENCE_LAGS_S:
        out[f'interpolated_msd_{round(t*1000)}ms_um2']=exact_lag_interpolated_msd(fr,xy,dt,t)
    out['trajectory_complexity_index']=f['fractal_dimension_observed']
    out['D_dcmss_gap_aware_whole_um2_s']=five_lag_D(fr,xy,False)/dt
    out['D_dcmss_compressed_whole_um2_s']=five_lag_D(fr,xy,True)/dt
    return out,support

def normalized_change(early,late):
    return (late-early)/(late+early) if np.isfinite(early) and np.isfinite(late) and early+late>0 else np.nan

def coordinate_temporal(fr,xy,dt):
    # Each step is counted only if both endpoints are in the window.
    t=(fr-fr[0])*dt; T=t[-1]; out={}; support={}
    for tag,W in [('fixed500ms',.5),('half',T/2),('third',T/3)]:
        for side,start,end in [('early',0,W),('late',T-W,T)]:
            m=(t>=start-1e-10)&(t<=end+1e-10)
            D,n=apparent_d(fr[m],xy[m],dt) if T>=W-1e-10 and m.sum()>=2 else (np.nan,0)
            out[f'{tag}_{side}_D_app']=D; support[f'{tag}_{side}_n_pairs']=n
        a,b=out[f'{tag}_early_D_app'],out[f'{tag}_late_D_app']
        out[f'{tag}_mobility_change_normalized']=normalized_change(a,b) if T>=2*W-1e-10 else np.nan
        out[f'{tag}_late_minus_early_D']=b-a if T>=2*W-1e-10 else np.nan
        out[f'{tag}_late_over_early_D']=divide(b,a) if T>=2*W-1e-10 else np.nan
        support[f'{tag}_window_s']=W
        support[f'{tag}_nonoverlap']=T>=2*W-1e-10
    vals=[]; mids=[]; W=EARLY_WINDOW_S
    for i in range(int(np.floor(T/W+1e-9))):
        m=(t>=i*W-1e-9)&(t<=(i+1)*W+1e-9)
        if m.sum()>=2:
            d,_=apparent_d(fr[m],xy[m],dt)
            if np.isfinite(d): vals.append(d); mids.append((i+.5)*W)
    out['local_D_sd']=np.std(vals,ddof=1) if len(vals)>=2 else np.nan
    out['local_D_slope_per_s']=np.polyfit(mids,vals,1)[0] if len(vals)>=3 else np.nan
    support['n_local_D_windows']=len(vals)
    return out,support

def physical_v2(fr,xy,dt):
    f,q,msd=physical_features(fr,xy,dt)
    a,b=coordinate_additions(fr,xy,dt,f,q,msd)
    t,qt=coordinate_temporal(fr,xy,dt)
    return {**f,**a,**{'temporal__'+k:v for k,v in t.items()}},{**q,**b,**qt}


# ===== [markdown cell 9] ========================================
# ## 3. Segment-level D corrections (F2)
# Preserve supplied D. Add original D divided by dt and a gap-aware five-lag DC-MSS-style estimate divided by dt. The latter requires at least 8 pairs at each of 5 lags; the separate reproduction diagnostic uses at least 1 pair to mirror the previous test. A corrected coefficient is an apparent mobility descriptor, not proof of Brownian motion. Aggregated median and weighted mean use valid segments, and support columns report how much time was covered. Occupancy-weighted contributions use zero only for genuinely absent states, and remain missing when a present state's segment D is incomplete. No correction to original state labels. Generalized moments are left unchanged until their precise convention is independently reproduced.


# ===== [code cell 10] ============================================
def corrected_segment_features(tid,sg,fr,xy,dt):
    records=[]
    for s in sg.itertuples():
        a,b=int(s.start_idx)-1,int(s.end_idx)
        ff,xx=fr[a:b],xy[a:b]; d=num(s.D)
        records.append(dict(track_id=tid,seg_idx=s.seg_idx,state=getattr(s,STATE_COL),
            duration_s=(ff[-1]-ff[0])*dt,n_points=len(ff),dt=dt,
            gap_fraction=1-len(ff)/(ff[-1]-ff[0]+1),D_original=d,
            D_original_corrected_units=d/dt if np.isfinite(d) and d>=0 else np.nan,
            D_dcmss_gap_aware=five_lag_D(ff,xx,False)/dt,
            D_reproduced_compressed_per_frame=five_lag_D(ff,xx,True,1),
            D_reproduced_aware_per_frame=five_lag_D(ff,xx,False,1)))
    df=pd.DataFrame(records); T=df.duration_s.sum(); out={}; support={}
    for state in ['global']+STATES:
        sub=df if state=='global' else df[df.state==state]
        total=sub.duration_s.sum()
        for col in ['D_original_corrected_units','D_dcmss_gap_aware']:
            v=sub[col]; good=np.isfinite(v)&(sub.duration_s>0); w=sub.duration_s
            a=finite(v); key=f'{state}_{col}'
            out[key+'_median']=np.median(a) if len(a) else np.nan
            out[key+'_time_weighted_mean']=weighted_mean(v,w)
            out[key+'_sd']=np.std(a,ddof=1) if len(a)>1 else np.nan
            support[key+'_n_valid']=len(a)
            support[key+'_time_coverage']=divide(w[good].sum(),total)
            if state!='global':
                out[key+'_occupancy_weighted']=0. if len(sub)==0 else (np.sum(v[good]*w[good])/T if T>0 and np.isclose(w[good].sum(),total) and good.any() else np.nan)
    return out,support,df


# ===== [markdown cell 11] ========================================
# ## 4. Apply additions to the same 5,000 tracks
# Read the already computed fingerprints and use exact original sample IDs. Save new columns separately and full augmented tables to the new folder. The original screening folder is never changed. A failed track is logged and stays in the output with missing new features. The original descriptor definitions and values remain untouched.


# ===== [code cell 12] ============================================


# ===== [code cell 13] ============================================
folder=ROOT/'datasets'/POPULATION
tracks=pd.read_parquet(folder/'tracks.parquet')
segment_path=folder/('segments_all.parquet' if POPULATION=='landing' else 'segments.parquet')
segments=pd.read_parquet(segment_path)
segments=segments[segments.analysis=='All'].copy()
assert tracks.track_id.is_unique
tracks_idx=tracks.set_index('track_id',drop=False)

def iter_inputs(selected_ids):
    selected=tracks_idx.loc[list(selected_ids)]
    sg=segments[segments.track_id.isin(selected_ids)]
    seg_groups=dict(tuple(sg.groupby('track_id',sort=False)))
    groups=selected.groupby('movie_id',sort=False)
    for i,(movie,g) in enumerate(groups,1):
        try:
            sp=pd.read_parquet(ROOT/'spots'/f'{movie}.parquet',columns=['track_id','frame','time_s','x','y'])
            sp=sp[sp.track_id.isin(g.track_id)]
            sp_groups=dict(tuple(sp.groupby('track_id',sort=False)))
        except Exception as exc:
            for tid in g.track_id: yield tid,None,repr(exc)
            continue
        for tid,tr in g.iterrows():
            try:
                result=validate_inputs(tr,sp_groups[tid],seg_groups[tid])
                yield tid,result,None
            except Exception as exc: yield tid,None,repr(exc)
        if i%25==0 or i==groups.ngroups: print(f'Movies {i}/{groups.ngroups}')

def indexed(rows,ids):
    return pd.DataFrame.from_dict(rows,orient='index').reindex(ids).rename_axis('track_id')

if RUN_CORRECTIONS:
    old={k:pd.read_parquet(SCREEN/f'{k}.parquet') for k in ['F1','F2','F3','QC']}
    ids=old['F1'].index.tolist()
    assert all(v.index.is_unique and v.index.equals(old['F1'].index) for v in old.values())
    added={k:{} for k in old}; errors=[]; drows=[]
    for tid,result,err in iter_inputs(ids):
        if err: errors.append(dict(track_id=tid,error=err)); continue
        try:
            sp,sg,fr,xy,dt=result
            f,q,msd=physical_features(fr,xy,dt)
            a,qa=coordinate_additions(fr,xy,dt,f,q,msd)
            b,qb,d=corrected_segment_features(tid,sg,fr,xy,dt)
            c,qc=coordinate_temporal(fr,xy,dt)
            c.pop('local_D_sd'); c.pop('local_D_slope_per_s')  # already stored in original F3
            added['F1'][tid]=a; added['F2'][tid]=b; added['F3'][tid]=c
            added['QC'][tid]={**qa,**qb,**qc}; drows.append(d)
        except Exception as exc: errors.append(dict(track_id=tid,error=repr(exc)))
    pd.DataFrame(errors,columns=['track_id','error']).to_csv(OUTPUT/'correction_errors.csv',index=False)
    if not added['F1']: raise RuntimeError('No corrections succeeded')
    additions={k:indexed(v,ids) for k,v in added.items()}
    for k,a in additions.items():
        a.to_parquet(OUTPUT/f'{k}_additions.parquet')
        # Keep original columns untouched even when a QC counter has the same name.
        a=a.rename(columns={c:c+'_v2' for c in a if c in old[k]})
        old[k].join(a).to_parquet(OUTPUT/f'{k}_augmented.parquet')
    segment_corrected=pd.concat(drows,ignore_index=True)
    segment_corrected.to_parquet(OUTPUT/'segment_D_corrected.parquet',index=False)
    availability=pd.concat([pd.DataFrame({'block':k,'feature':a.columns,'available_pct':a.notna().mean().values*100}) for k,a in additions.items() if k!='QC'],ignore_index=True)
    availability.to_csv(OUTPUT/'additions_availability.csv',index=False)
    display(availability.round(2)); print('Correction failures:',len(errors))
    d=segment_corrected.copy(); d['gap_group']=np.where(d.gap_fraction>0,'gappy','gap-free')
    d['relative_change_pct']=100*(d.D_dcmss_gap_aware/d.D_original_corrected_units.where(d.D_original_corrected_units>0)-1)
    dsummary=d.groupby(['state','gap_group']).relative_change_pct.agg(N_valid='count',median='median',mean='mean',sd='std')
    dsummary.to_csv(OUTPUT/'corrected_D_summary.csv'); display(dsummary)


# ===== [markdown cell 14] ========================================
# ## 5. Reference selection
# Use the full cleaned population, not just the screening sample, to find suitable long trajectories. Require zero missing detections and exactly one original segment (a conservative homogeneity proxy, not proof of stationarity). Sampling is intentionally balanced across states and length bands where available; it is not a prevalence estimate. For the gap experiment cap reference length at 200 spots using a randomly chosen continuous window. For truncation use fixed reference windows of 100 and 200 spots; compare every shorter window to the same parent reference. Sparse strata are reported rather than silently replaced. The same original parent may appear in multiple reference designs, so do not treat results across designs as independent.


# ===== [code cell 15] ============================================
# Derive labels from the actual All segments rather than relying on occupancy metadata.
sizes=segments.groupby('track_id').size()
one_ids=sizes.index[sizes.eq(1)]
single_labels=segments[segments.track_id.isin(one_ids)].set_index('track_id')[STATE_COL]
refpool=tracks[tracks.track_id.isin(one_ids)&tracks.n_gaps.eq(0)].copy()
refpool['state']=refpool.track_id.map(single_labels)
refpool=refpool[refpool.state.isin(STATES)&(refpool.n_spots>=25)]
refpool['length_band']=pd.cut(refpool.n_spots,[25,40,80,200,np.inf],right=False,labels=['25–39','40–79','80–199','200+'])
rng=np.random.default_rng(SEED)
manifest=[]; coverage=[]
def sample_group(g,n):
    return g.sample(n=min(n,len(g)),random_state=int(rng.integers(0,2**31-1)))
for state in STATES:
    for band in ['25–39','40–79','80–199','200+']:
        g=refpool[(refpool.state==state)&(refpool.length_band==band)]
        n=min(GAP_PER_STRATUM,len(g)); coverage.append(dict(experiment='gaps',state=state,stratum=band,eligible=len(g),selected=n if RUN_GAPS else 0))
        if RUN_GAPS:
            for r in sample_group(g,n).itertuples(): manifest.append(dict(experiment='gaps',track_id=r.track_id,state=state,stratum=band,reference_n=min(r.n_spots,GAP_MAX_REFERENCE_SPOTS)))
    for N in LENGTH_REFERENCE_SPOTS:
        g=refpool[(refpool.state==state)&(refpool.n_spots>=N)]
        n=min(LENGTH_PER_STATE,len(g)); coverage.append(dict(experiment='length',state=state,stratum=str(N),eligible=len(g),selected=n if RUN_LENGTH else 0))
        if RUN_LENGTH:
            for r in sample_group(g,n).itertuples(): manifest.append(dict(experiment='length',track_id=r.track_id,state=state,stratum=str(N),reference_n=N))
manifest=pd.DataFrame(manifest); coverage=pd.DataFrame(coverage)
coverage.to_csv(OUTPUT/'reference_sampling_coverage.csv',index=False); display(coverage)
if manifest.empty: raise RuntimeError('No reference tracks selected; check settings and pool')
manifest['reference_id']=[f'R{i:04d}' for i in range(len(manifest))]
manifest.to_csv(OUTPUT/'reference_manifest_requested.csv',index=False)


# ===== [markdown cell 16] ========================================
# ## 6. Controlled perturbations
# **Gaps:** remove exactly floor(g × N) interior observations; retain first and last frame. Isolated losses never touch; burst losses form runs of 2–4 missing frames (a single loss is unavoidable for some rounded counts). Randomize positions; actual fraction is recorded. The two patterns are controlled stress tests, not a fitted model of real missingness. Never compress the original frame numbers. **Length:** extract randomly positioned contiguous windows of N spots, keeping dt fixed. Draw distinct starts without replacement when possible. A complete reference may be reused across several shorter sizes. No rejection of perturbed tracks on cleaning criteria (report eligibility separately) so missing-feature failures remain visible.


# ===== [code cell 17] ============================================
def gap_mask(n, fraction, pattern, rng):
    m=int(np.floor(n*fraction+1e-9)); keep=np.ones(n,dtype=bool)
    if m==0: return keep
    if pattern=='isolated': sizes=[1]*m
    elif pattern=='bursts_2_to_4':
        sizes=[]; rem=m
        while rem:
            opts=[k for k in [2,3,4] if k<=rem and rem-k!=1]
            k=int(rng.choice(opts)) if opts else rem
            if k>4: raise ValueError('invalid burst length')
            sizes.append(k); rem-=k
    else: raise ValueError(pattern)
    # Mandatory retained points at endpoints and between bursts; distribute remaining points randomly.
    b=len(sizes); slack=n-m-(b+1)
    if slack<0: raise ValueError('Gap pattern cannot fit')
    extra=rng.multinomial(slack,np.ones(b+1)/(b+1))
    pos=1+extra[0]
    for j,k in enumerate(sizes):
        keep[pos:pos+k]=False; pos+=k+1+extra[j+1]
    assert keep[0] and keep[-1] and (~keep).sum()==m
    assert np.diff(np.flatnonzero(keep)).max()<= (2 if pattern=='isolated' else 5)
    return keep

def gap_qc(fr,dt):
    n=len(fr); span=int(fr[-1]-fr[0]+1); gap=1-n/span
    W=max(1,int(round(.5/dt)))
    present=np.zeros(span,dtype=int); present[fr-fr[0]]=1
    if span>=W:
        count=np.convolve(present,np.ones(W,dtype=int),mode='valid')
        bad=float(np.mean(1-count/W>.30+1e-12))
    else: bad=np.nan
    return dict(n_observed=n,duration_s=(span-1)*dt,actual_gap_fraction=gap,
                max_missing_run=int(np.diff(fr).max()-1),bad_window_fraction=bad,
                passes_basic_cleaning=bool(n>=20 and (span-1)*dt>=.25 and gap<=.20+1e-12 and (np.isnan(bad) or bad<=.10+1e-12)))

rng=np.random.default_rng(SEED+1)
refs=[]; trials=[]; reliability_errors=[]
manifest_groups=dict(tuple(manifest.groupby('track_id',sort=False)))
for tid,result,err in iter_inputs(manifest.track_id.unique()):
    if err:
        for r in manifest_groups[tid].itertuples(): reliability_errors.append(dict(reference_id=r.reference_id,track_id=tid,stage='input',error=err))
        continue
    sp,sg,fr,xy,dt=result
    for r in manifest_groups[tid].itertuples():
        try:
            assert len(sg)==1 and np.all(np.diff(fr)==1) and len(fr)>=r.reference_n
            N=int(r.reference_n); start=int(rng.integers(0,len(fr)-N+1)); ff=fr[start:start+N]; xx=xy[start:start+N]
            base,qs=physical_v2(ff,xx,dt)
            common=dict(reference_id=r.reference_id,track_id=tid,experiment=r.experiment,state=r.state,stratum=r.stratum,reference_n=N,dt=dt,reference_start_frame=int(ff[0]),well_id=tracks_idx.at[tid,'well_id'])
            refs.append({**common,**gap_qc(ff,dt),**base})
            jobs=[]
            if r.experiment=='gaps':
                for level in GAP_LEVELS:
                    for pattern in GAP_PATTERNS:
                        for rep in range(N_REPEATS):
                            mask=gap_mask(N,level,pattern,rng); jobs.append((level,pattern,rep,ff[mask],xx[mask],-1))
            else:
                for k in LENGTH_TARGET_SPOTS:
                    if k>=N: continue
                    starts=rng.choice(N-k+1,size=min(N_REPEATS,N-k+1),replace=False)
                    for rep,j in enumerate(starts): jobs.append((k,'contiguous',rep,ff[j:j+k],xx[j:j+k],int(j)))
            for level,pattern,rep,f2,x2,j in jobs:
                try:
                    feat,support=physical_v2(f2,x2,dt)
                    trials.append({**common,'level':level,'pattern':pattern,'repeat':rep,'window_start_offset':j,**gap_qc(f2,dt),**feat})
                except Exception as exc:
                    # Retain failed attempts in denominator with all features missing.
                    trials.append({**common,'level':level,'pattern':pattern,'repeat':rep,'window_start_offset':j,**gap_qc(f2,dt)})
                    reliability_errors.append(dict(reference_id=r.reference_id,track_id=tid,stage='trial',level=level,pattern=pattern,repeat=rep,error=repr(exc)))
        except Exception as exc: reliability_errors.append(dict(reference_id=r.reference_id,track_id=tid,stage='reference',error=repr(exc)))
    if len(refs)%20==0: print(f'{len(refs)} references, {len(trials)} trial windows')
refs=pd.DataFrame(refs); trials=pd.DataFrame(trials)
pd.DataFrame(reliability_errors,columns=['reference_id','track_id','stage','level','pattern','repeat','error']).to_csv(OUTPUT/'reliability_errors.csv',index=False)
if refs.empty or trials.empty: raise RuntimeError('No successful reference/trial data')
refs.to_parquet(OUTPUT/'reliability_reference_features.parquet',index=False)
trials.to_parquet(OUTPUT/'reliability_trial_features.parquet',index=False)
print('References:',len(refs),'| Trials:',len(trials),'| Logged errors:',len(reliability_errors))
display(trials.groupby(['experiment','stratum','level','pattern']).agg(N_trials=('reference_id','size'),N_refs=('reference_id','nunique'),median_actual_gaps=('actual_gap_fraction','median'),pass_pct=('passes_basic_cleaning',lambda x:100*x.mean())).round(3))


# ===== [markdown cell 18] ========================================
# ## 7. Paired reliability metrics
# For each feature and experimental setting report reference availability, perturbed availability, paired availability, signed bias, MAE, RMSE, median absolute relative deviation (only nonzero reference), and within-reference SD of the paired changes. Each reference receives equal weight for error metrics: first average within reference, then average across references. Scale RMSE by the IQR of the valid reference values within the same state/reference-length stratum (or all states for the pooled row); undefined if IQR is zero. This is a descriptive sensitivity metric, **not** a standard error or calibrated confidence interval. Retain absolute errors for signed, zero-valued or bounded features; relative errors can explode near zero. Availability and attempted trials include failures. Pooling across states is descriptive for this intentionally balanced sample, not an estimate for the entire population.


# ===== [code cell 19] ============================================
# Identify descriptors explicitly; metadata is not a fingerprint.
example_f,_=physical_v2(np.arange(40),np.column_stack([np.arange(40),np.sin(np.arange(40))])*.01,.02)
features=list(example_f)
for c in features:
    if c not in trials: trials[c]=np.nan
    if c not in refs: refs[c]=np.nan
ref_index=refs.set_index('reference_id')
assert ref_index.index.is_unique
rows=[]
# Separate each reference-length stratum to avoid changing parent composition with target length.
for (ex,stratum,level,pattern),g0 in trials.groupby(['experiment','stratum','level','pattern'],sort=False):
    for state,g in [('all',g0)]+list(g0.groupby('state',sort=False)):
        ix=g.reference_id.to_numpy(); A=ref_index.loc[ix,features].to_numpy(float); B=g[features].to_numpy(float)
        A[~np.isfinite(A)]=np.nan; B[~np.isfinite(B)]=np.nan
        D=B-A; unique_ids=pd.unique(ix); base=ref_index.loc[unique_ids,features].to_numpy(float)
        base[~np.isfinite(base)]=np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            scale=np.nanpercentile(base,75,axis=0)-np.nanpercentile(base,25,axis=0)
        # per-reference summaries, avoiding treating repeated windows as independent observations
        delta=pd.DataFrame(D,columns=features); delta['ref']=ix
        grouped=delta.groupby('ref',sort=False)
        bias=grouped[features].mean().mean(); mae=pd.DataFrame(np.abs(D),columns=features).groupby(ix).mean().mean()
        rmse=np.sqrt(pd.DataFrame(D**2,columns=features).groupby(ix).mean().mean())
        within=grouped[features].std().mean()
        relative=np.full_like(D,np.nan); np.divide(np.abs(D),np.abs(A),out=relative,where=np.isfinite(A)&(A!=0))
        medrel=pd.DataFrame(relative,columns=features).groupby(ix).median().median()*100
        both=np.isfinite(D); refok=np.isfinite(A); pertok=np.isfinite(B)
        parents=pd.DataFrame(both,columns=features).groupby(ix).any().sum()
        for j,f in enumerate(features):
            rows.append(dict(experiment=ex,stratum=stratum,level=level,pattern=pattern,state=state,feature=f,
                N_references=len(unique_ids),N_references_paired=int(parents[f]),N_trials=len(g),N_paired=int(both[:,j].sum()),
                reference_available_pct=100*np.isfinite(base[:,j]).mean(),trial_available_pct=100*pertok[:,j].mean(),
                retained_availability_pct=100*both[:,j].sum()/refok[:,j].sum() if refok[:,j].sum() else np.nan,
                bias=bias[f],MAE=mae[f],RMSE=rmse[f],median_abs_relative_pct=medrel[f],mean_within_reference_sd=within[f],
                reference_IQR=scale[j],RMSE_over_IQR=rmse[f]/scale[j] if scale[j]>0 else np.nan))
summary=pd.DataFrame(rows)
summary.to_csv(OUTPUT/'reliability_summary.csv',index=False)
focus=['D_app_lag1','alpha','msd_100ms_um2','interpolated_msd_100ms_um2','radius_gyration_um','asymmetry_wagner','straightness_observed','step_um_cv','mss_slope','turn_mean_cos','displacement_autocorr_normalized','temporal__half_mobility_change_normalized']
display(summary[(summary.state=='all')&summary.feature.isin(focus)&(summary.experiment=='gaps')&(summary.level==.2)][['stratum','pattern','feature','N_references_paired','trial_available_pct','bias','RMSE_over_IQR']].round(3))


# ===== [markdown cell 20] ========================================
# ## 8. Visual review
# Select one reference stratum at a time, because the reference length and state affect reliability. RMSE/IQR is a useful dimensionless comparison but not a universal pass/fail threshold. Inspect the absolute bias and availability alongside it.


# ===== [code cell 21] ============================================
def plot_reliability(experiment,stratum,state='all',metric='RMSE_over_IQR',selected_features=None):
    if selected_features is None: selected_features=focus[:8]
    d=summary[(summary.experiment==experiment)&(summary.stratum.astype(str)==str(stratum))&(summary.state==state)&summary.feature.isin(selected_features)]
    if d.empty: print('No data for this selection'); return
    for pattern,g in d.groupby('pattern'):
        fig,ax=plt.subplots(figsize=(10,5))
        for feat,h in g.groupby('feature'):
            h=h.sort_values('level'); x=h.level*(100 if experiment=='gaps' else 1)
            ax.plot(x,h[metric],marker='o',label=feat)
        ax.set(xlabel='Target gap fraction [%]' if experiment=='gaps' else 'Window length [spots]',ylabel=metric,title=f'{experiment} | {stratum} | {state} | {pattern}')
        ax.legend(bbox_to_anchor=(1.02,1),loc='upper left'); ax.grid(alpha=.2); plt.tight_layout(); plt.show()
plot_reliability('gaps','80–199')
plot_reliability('length','200')
plot_reliability('length','200',metric='trial_available_pct')


# ===== [markdown cell 22] ========================================
# ## 9. Does shortening itself increase apparent D?
# Compare the same recorded trajectory at different observation lengths. Use equal parent weight, and summarize by reference length and state. A systematic difference may be finite-sample behavior or real within-track variation; this experiment cannot establish entry, nor fully reproduce tracking-related selection.


# ===== [code cell 23] ============================================
x=summary[(summary.experiment=='length')&(summary.feature=='D_app_lag1')]
display(x[['stratum','state','level','N_references_paired','bias','MAE','median_abs_relative_pct','trial_available_pct']].round(4))
for stratum,g in x.groupby('stratum'):
    fig,ax=plt.subplots(figsize=(8,4))
    for state,h in g.groupby('state'):
        h=h.sort_values('level'); ax.plot(h.level,h.bias,marker='o',label=state)
    ax.axhline(0,linestyle='--',linewidth=1); ax.set(xlabel='Window length [spots]',ylabel='Mean paired D difference [µm²/s]',title=f'Apparent D shortening test | reference {stratum} spots'); ax.legend();plt.tight_layout();plt.show()
config=dict(seed=SEED,state_col=STATE_COL,gap_levels=GAP_LEVELS,gap_patterns=GAP_PATTERNS,gap_per_stratum=GAP_PER_STRATUM,gap_max_reference_spots=GAP_MAX_REFERENCE_SPOTS,length_reference_spots=LENGTH_REFERENCE_SPOTS,length_target_spots=LENGTH_TARGET_SPOTS,length_per_state=LENGTH_PER_STATE,n_repeats=N_REPEATS,min_pairs=MIN_PAIRS,min_moment_pairs=MIN_MOMENT_PAIRS,max_msd_lag_s=MAX_MSD_LAG_S,min_fit_lags=MIN_FIT_LAGS,reference_lags_s=REFERENCE_LAGS_S,lag_rel_tol=LAG_REL_TOL,early_window_s=EARLY_WINDOW_S,population=POPULATION,screen=str(SCREEN))
(OUTPUT/'reliability_config.json').write_text(json.dumps(config,indent=2))
print('Results saved to',OUTPUT)


# ===== [markdown cell 24] ========================================
# ## Next decisions (not automated)
# - Compare corrected D with original and independently calculated D, and check coverage by state.
# - Review availability of interpolated MSD, normalized autocorrelation and relative-window descriptors.
# - Compare gap sensitivity and length sensitivity within each state, including rare groups with limited reference coverage.
# - Prioritize features with meaningful physical interpretation, stable values, acceptable availability and limited redundancy. Do not exclude descriptors simply because they measure true spatial exploration over longer times.
# - Extend to regular temporal downsampling, localization noise, and rerunning DC-MSS if its preprocessing is available. Joint trial features are retained for later cluster-assignment sensitivity analysis; they are not posterior distributions for individual real gappy tracks.


# ===== [code cell 25] ============================================


# ===== [code cell 26] ============================================


# ===== [code cell 27] ============================================
