"""Code cells extracted from viral_fingerprint_downsampling.ipynb (read-only copy)."""


# ===== [markdown cell 0] ========================================
# # Viral motion fingerprint — temporal downsampling reliability
# Run after the reliability notebook. Reuses its exact coordinate extraction functions and saved reference windows. No clustering, state relabeling, imputation or modification of previous results.
# 
# For each gap-free reference, retain every k-th detection (k=2,3,4) at all possible phase offsets. Reindex retained frames to consecutive integers and multiply dt by k; do not count these regular losses as gaps. Compare each trial with the contiguous original-resolution window covering exactly the same first and last detections. This controls observation time within each comparison, although the matched span is slightly shorter than the full reference. Downsampling also reduces sample support; it does not reproduce exposure/blur, localization noise or tracking differences of a true slower acquisition.
# 
# Use both previous reference sets separately (they may share particles). Original motion labels are only strata, not recomputed. The 92 coordinate descriptors are tested, plus robust step CV. The state-dependent F2/F3 descriptors require rerunning the segmentation and are not assessed here. Common-physical-lag diagnostics isolate the changed lag selection from the effect of observing fewer pairs. No new feature is selected automatically.


# ===== [code cell 1] ============================================
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from scipy.stats import kurtosis, skew
from IPython.display import display
import warnings, json

ROOT = Path.cwd() / "cleaned_data"  # EDIT: exact same ROOT as previous notebook
ROOT = Path(r"C:\PROJECT_ROOT\cleaned_data")
PREVIOUS = ROOT / "feature_corrections_reliability_v1"
OUTPUT = ROOT / "feature_temporal_downsampling_v1"
POPULATION = "all"
FACTORS = [2, 3, 4]
REFERENCE_EXPERIMENTS = ["gaps", "length"]
PILOT_MAX_PER_STRATUM = None  # e.g. 2 for a quick test; None = all saved references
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
assert all(isinstance(k,int) and k>=2 for k in FACTORS)
assert len(set(FACTORS)) == len(FACTORS)
required = [ROOT/'datasets'/POPULATION/'tracks.parquet', ROOT/'datasets'/POPULATION/'segments.parquet', ROOT/'spots', PREVIOUS/'reliability_reference_features.parquet']
for p in required: print(p.exists(), p)
if not all(p.exists() for p in required): raise FileNotFoundError('Edit ROOT/PREVIOUS to match your actual directories')
OUTPUT.mkdir(parents=True, exist_ok=True)


# ===== [markdown cell 2] ========================================
# ## 1. Original extraction functions (copied unchanged)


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


# ===== [markdown cell 6] ========================================
# ## 2. Reload exact reference windows and original coordinates


# ===== [code cell 7] ============================================
saved = pd.read_parquet(PREVIOUS/'reliability_reference_features.parquet')
required_cols = ['reference_id','track_id','experiment','state','stratum','reference_n','dt','reference_start_frame']
assert set(required_cols).issubset(saved.columns), saved.columns.tolist()
manifest = saved.loc[saved.experiment.isin(REFERENCE_EXPERIMENTS),required_cols].copy()
assert manifest.reference_id.is_unique
if PILOT_MAX_PER_STRATUM is not None:
    manifest = (manifest.groupby(['experiment','stratum','state'], group_keys=False)
                .apply(lambda g:g.sample(min(len(g),PILOT_MAX_PER_STRATUM),random_state=SEED))
                .reset_index(drop=True))
assert not manifest.empty
manifest.to_csv(OUTPUT/'reference_manifest.csv',index=False)
display(manifest.groupby(['experiment','stratum','state']).size().rename('N_windows').reset_index())


# ===== [code cell 8] ============================================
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



# ===== [markdown cell 9] ========================================
# ## 3. Construct matched observation windows
# Example: factor 3, offset 1 retains indices 1, 4, 7, ...; the comparison baseline is every original observation from index 1 through the last retained index. Both span identical physical time. Include all phase offsets rather than randomly selecting repeated copies of them. Record windows that fall below the original 20-spot cleaning threshold; do not discard them silently. Report availability and errors both for all attempts and for supported windows.
# 
# Additional diagnostic: calculate D using the same first five coarse physical lags on both fine and coarse samples. For alpha, use common coarse lags within the original 0.2 s / quarter-duration fitting limit, requiring three valid lags. These matched-lag descriptors are diagnostic only, not replacements for the existing features.


# ===== [code cell 10] ============================================
def extract(fr, xy, dt):
    f,q = physical_v2(fr,xy,dt)
    f['step_cv_robust'] = divide(f['step_um_iqr'], f['step_um_median'])
    return f,q

example_f,_=extract(np.arange(100),np.column_stack([np.arange(100),np.sin(np.arange(100))])*.01,.02)
FEATURES = list(example_f)
COMMON = ['D_common_lags_um2_s','alpha_common_lags']
FEATURES += COMMON

def matched_lag_diagnostics(fine_xy, coarse_xy, dt, k):
    # Same physical lag grid, different numbers of contributing displacement pairs.
    fine_fr=np.arange(len(fine_xy)); coarse_fr=np.arange(len(coarse_xy))
    T=(len(fine_xy)-1)*dt
    coarse_dt=k*dt
    maxk=max(5,int(np.floor(min(MAX_MSD_LAG_S,T/4)/coarse_dt+1e-9)))
    rows=[]
    for j in range(1,maxk+1):
        a=lag_vectors(fine_fr,fine_xy,j*k); b=lag_vectors(coarse_fr,coarse_xy,j)
        if min(len(a),len(b))<MIN_PAIRS: continue
        A=np.mean(np.sum(a*a,axis=1)); B=np.mean(np.sum(b*b,axis=1))
        if A>0 and B>0 and np.isfinite([A,B]).all(): rows.append((j,j*coarse_dt,A,B))
    d=pd.DataFrame(rows,columns=['k','tau','fine','coarse'])
    a={x:np.nan for x in COMMON}; b=a.copy()
    first=d[d.k<=5]
    if len(first)==5:
        for out,col in [(a,'fine'),(b,'coarse')]:
            out[COMMON[0]]=np.exp(np.mean(np.log(first[col]/first.tau)))/4
    fit=d[d.tau<=min(MAX_MSD_LAG_S,T/4)+1e-10]
    if len(fit)>=MIN_FIT_LAGS:
        for out,col in [(a,'fine'),(b,'coarse')]:
            out[COMMON[1]]=np.polyfit(np.log(fit.tau),np.log(fit[col]),1)[0]
    return a,b,len(fit)

def make_pair(ff,xx,dt,k,phase):
    ix=np.arange(phase,len(ff),k)
    if len(ix)<2: raise ValueError('Fewer than two retained observations')
    lo,hi=ix[0],ix[-1]
    fine=xx[lo:hi+1]; coarse=xx[ix]
    fine_fr=np.arange(len(fine)); coarse_fr=np.arange(len(coarse))
    assert np.all(np.diff(ff[ix])==k)
    assert np.isclose((len(fine)-1)*dt,(len(coarse)-1)*dt*k)
    a,qa=extract(fine_fr,fine,dt); b,qb=extract(coarse_fr,coarse,dt*k)
    da,db,nfit=matched_lag_diagnostics(fine,coarse,dt,k)
    return {**a,**da},{**b,**db},qa,qb,nfit,int(ff[lo]),int(ff[hi])


# ===== [code cell 11] ============================================
baseline_rows=[]; trial_rows=[]; errors=[]; ref_checks=[]
manifest_groups=dict(tuple(manifest.groupby('track_id',sort=False)))
for tid,result,err in iter_inputs(manifest.track_id.unique()):
    for r in manifest_groups[tid].itertuples():
        try:
            if err: raise ValueError(err)
            sp,sg,fr,xy,dt=result
            assert len(sg)==1 and np.all(np.diff(fr)==1)
            assert sg.iloc[0][STATE_COL]==r.state and np.isclose(dt,r.dt,rtol=1e-8)
            start=np.searchsorted(fr,r.reference_start_frame); N=int(r.reference_n)
            ff=fr[start:start+N]; xx=xy[start:start+N]
            assert len(ff)==N and ff[0]==r.reference_start_frame
            # Verify that the previous reference D is reproduced before testing.
            full,_=extract(ff,xx,dt)
            oldD=saved.loc[saved.reference_id.eq(r.reference_id),'D_dcmss_gap_aware_whole_um2_s'].iloc[0]
            newD=full['D_dcmss_gap_aware_whole_um2_s']
            ok=np.isclose(oldD,newD,rtol=1e-8,atol=1e-12,equal_nan=True)
            ref_checks.append(dict(reference_id=r.reference_id,track_id=tid,old_D=oldD,new_D=newD,match=ok))
            if not ok: raise ValueError('Saved reference D does not reproduce')
        except Exception as exc:
            errors.append(dict(reference_id=r.reference_id,track_id=tid,stage='reference',error=repr(exc)))
            # Preserve attempted rows for availability denominators.
            for k in FACTORS:
                for phase in range(k):
                    n=len(range(phase,int(r.reference_n),k)); T=(n-1)*r.dt*k
                    common=dict(pair_id=f'{r.reference_id}_k{k}_p{phase}',reference_id=r.reference_id,track_id=tid,source_experiment=r.experiment,stratum=str(r.stratum),state=r.state,factor=k,phase=phase,reference_n=int(r.reference_n),dt_original_s=r.dt,dt_downsampled_s=r.dt*k,dt_group_ms=int(min([20,24,33,50],key=lambda x:abs(x-r.dt*1000))),n_fine=(n-1)*k+1,n_coarse=n,matched_duration_s=T,passes_basic_cleaning=n>=20 and T>=.25)
                    baseline_rows.append(common.copy()); trial_rows.append(common.copy())
            continue
        for k in FACTORS:
            for phase in range(k):
                n=len(range(phase,N,k)); T=(n-1)*dt*k
                common=dict(pair_id=f'{r.reference_id}_k{k}_p{phase}',reference_id=r.reference_id,track_id=tid,source_experiment=r.experiment,stratum=str(r.stratum),state=r.state,factor=k,phase=phase,reference_n=N,dt_original_s=dt,dt_downsampled_s=dt*k,dt_group_ms=int(min([20,24,33,50],key=lambda x:abs(x-dt*1000))),n_fine=(n-1)*k+1,n_coarse=n,matched_duration_s=T,passes_basic_cleaning=n>=20 and T>=.25)
                try:
                    a,b,qa,qb,nfit,first,last=make_pair(ff,xx,dt,k,phase)
                    common.update(first_original_frame=first,last_original_frame=last,n_common_fit_lags=nfit)
                    baseline_rows.append({**common,**a,'n_fit_lags':qa['n_fit_lags'],'n_lag1_pairs':qa['n_lag1_pairs']})
                    trial_rows.append({**common,**b,'n_fit_lags':qb['n_fit_lags'],'n_lag1_pairs':qb['n_lag1_pairs']})
                except Exception as exc:
                    errors.append(dict(reference_id=r.reference_id,track_id=tid,stage='pair',factor=k,phase=phase,error=repr(exc)))
                    baseline_rows.append(common.copy()); trial_rows.append(common.copy())
base=pd.DataFrame(baseline_rows); trial=pd.DataFrame(trial_rows)
for f in FEATURES:
    if f not in base: base[f]=np.nan
    if f not in trial: trial[f]=np.nan
assert base.pair_id.is_unique and base.pair_id.equals(trial.pair_id)
assert len(trial)==len(manifest)*sum(FACTORS)
base.to_parquet(OUTPUT/'downsampling_matched_baselines.parquet',index=False)
trial.to_parquet(OUTPUT/'downsampling_trials.parquet',index=False)
pd.DataFrame(errors,columns=['reference_id','track_id','stage','factor','phase','error']).to_csv(OUTPUT/'downsampling_errors.csv',index=False)
pd.DataFrame(ref_checks).to_csv(OUTPUT/'reference_reproduction.csv',index=False)
print(f'{len(manifest)} references | {len(trial)} attempted pairs | {len(errors)} logged errors')
coverage=trial.groupby(['source_experiment','stratum','factor','dt_group_ms','state']).agg(N_trials=('pair_id','size'),N_references=('reference_id','nunique'),N_tracks=('track_id','nunique'),median_n_coarse=('n_coarse','median'),median_dt_ms=('dt_downsampled_s',lambda x:1000*x.median()),pass_pct=('passes_basic_cleaning',lambda x:100*x.mean())).reset_index()
coverage.to_csv(OUTPUT/'downsampling_coverage.csv',index=False)
display(coverage.head(30))


# ===== [markdown cell 12] ========================================
# ## 4. Reliability metrics
# Equal weight per reference window: first aggregate squared errors over phases, then average across windows. Never pool source experiments or reference-length strata in the same estimate. RMSE/IQR uses the distribution of per-reference median matched-baseline values (one value per reference). Report both all attempts and the subset meeting the original minimum spot/duration rule. Conditioning on successful estimates may hide failures, so always inspect availability alongside errors. Relative errors exclude zero baseline values. A single reference (e.g. long directed tracks) cannot establish between-particle reliability.


# ===== [code cell 13] ============================================
def summarize(base,trial,features,include_dt=False):
    rows=[]
    group_cols=['source_experiment','stratum','factor']+(['dt_group_ms'] if include_dt else [])
    for population, data in [('all_attempts',trial),('cleaning_pass',trial[trial.passes_basic_cleaning])]:
        for keys,g0 in data.groupby(group_cols,sort=False):
            label=dict(zip(group_cols,keys)); label.setdefault('dt_group_ms','all')
            for state,g in [('all',g0)]+list(g0.groupby('state',sort=False)):
                ids=g.reference_id.to_numpy(); ix=g.index
                A=base.loc[ix,features].to_numpy(float); B=g[features].to_numpy(float)
                A[~np.isfinite(A)]=np.nan; B[~np.isfinite(B)]=np.nan
                D=B-A; valid=np.isfinite(D); av=np.isfinite(A); bv=np.isfinite(B)
                def per_ref(x): return pd.DataFrame(x,columns=features).groupby(ids,sort=False)
                baseline_ref=per_ref(A).median()
                scale=baseline_ref.quantile(.75)-baseline_ref.quantile(.25)
                bias=per_ref(D).mean().mean(); mae=per_ref(abs(D)).mean().mean()
                rmse=np.sqrt(per_ref(D**2).mean().mean()); within=per_ref(D).std().mean()
                rel=np.full_like(D,np.nan); np.divide(abs(D),abs(A),out=rel,where=av&(A!=0))
                medrel=per_ref(rel).median().median()*100
                parent_n=per_ref(valid).any().sum()
                refavail=per_ref(av).mean().mean()*100; trialavail=per_ref(bv).mean().mean()*100
                for j,f in enumerate(features):
                    rows.append(dict(**label,population=population,state=state,feature=f,N_references=g.reference_id.nunique(),N_tracks=g.track_id.nunique(),N_references_paired=int(parent_n[f]),N_trials=len(g),N_paired=int(valid[:,j].sum()),reference_available_pct=refavail[f],trial_available_pct=trialavail[f],retained_availability_pct=100*valid[:,j].sum()/av[:,j].sum() if av[:,j].sum() else np.nan,bias=bias[f],MAE=mae[f],RMSE=rmse[f],median_abs_relative_pct=medrel[f],mean_within_reference_sd=within[f],reference_IQR=scale[f],RMSE_over_IQR=rmse[f]/scale[f] if scale[f]>0 else np.nan))
    return pd.DataFrame(rows)
summary=summarize(base,trial,FEATURES)
by_dt=summarize(base,trial,FEATURES,include_dt=True)
summary.to_csv(OUTPUT/'downsampling_summary.csv',index=False)
by_dt.to_csv(OUTPUT/'downsampling_summary_by_frame_interval.csv',index=False)
focus=['D_dcmss_gap_aware_whole_um2_s','D_app_lag1','alpha_nonnegative','radius_gyration_um','asymmetry_wagner','displacement_autocorr_normalized','trajectory_complexity_index','temporal__half_mobility_change_normalized','step_cv_robust','interpolated_msd_100ms_um2','D_common_lags_um2_s','alpha_common_lags']
view=summary[(summary.population=='all_attempts')&(summary.source_experiment=='length')&(summary.stratum=='200')&(summary.state=='all')&summary.feature.isin(focus)]
display(view.pivot(index='feature',columns='factor',values='RMSE_over_IQR').round(3))
display(view.pivot(index='feature',columns='factor',values='trial_available_pct').round(1))


# ===== [markdown cell 14] ========================================
# ## 5. Visual review — selected descriptors and sample support


# ===== [code cell 15] ============================================
def plot_downsampling(source='length',stratum='200',state='all',population='all_attempts',metric='RMSE_over_IQR',selected=None):
    selected=focus[:8] if selected is None else selected
    d=summary[(summary.source_experiment==source)&(summary.stratum==str(stratum))&(summary.state==state)&(summary.population==population)&summary.feature.isin(selected)]
    fig,ax=plt.subplots(figsize=(9,5))
    for name,g in d.groupby('feature'):
        g=g.sort_values('factor'); ax.plot(g.factor,g[metric],marker='o',label=name)
    ax.set(xlabel='Downsampling factor',ylabel=metric,title=f'{source} / {stratum} spots / {state} / {population}',xticks=FACTORS)
    ax.legend(fontsize=8,bbox_to_anchor=(1.02,1),loc='upper left'); ax.grid(alpha=.2); plt.tight_layout(); plt.show()
plot_downsampling()
plot_downsampling(metric='trial_available_pct')
plot_downsampling(selected=['D_dcmss_gap_aware_whole_um2_s','D_common_lags_um2_s','alpha_nonnegative','alpha_common_lags'])


# ===== [markdown cell 16] ========================================
# ## 6. Joint perturbation errors
# Preserve the full joint error vectors for future assignment-stability experiments. The error correlation matrix removes each reference's mean over offsets separately within each factor/setting. It describes offset-to-offset variability, not total cross-reference bias or independent particle-level uncertainty. Require at least 10 reference windows and 20 paired phase observations per correlation. Output support counts. Do not mix different source reference sets.


# ===== [code cell 17] ============================================
err=trial[['pair_id','reference_id','track_id','source_experiment','stratum','state','factor','phase','dt_original_s','dt_downsampled_s','dt_group_ms','n_coarse','passes_basic_cleaning']].copy()
for f in FEATURES: err[f]=(trial[f]-base[f]).replace([np.inf,-np.inf],np.nan)
err.to_parquet(OUTPUT/'downsampling_joint_errors.parquet',index=False)
rows=[]
for keys,g in err.groupby(['source_experiment','stratum','factor'],sort=False):
    for state,h in [('all',g)]+list(g.groupby('state',sort=False)):
        centered=h[focus]-h.groupby('reference_id')[focus].transform('mean')
        for i,a in enumerate(focus):
            for b in focus[i+1:]:
                ok=centered[[a,b]].notna().all(axis=1)
                nr=h.loc[ok,'reference_id'].nunique(); n=int(ok.sum())
                rho=centered.loc[ok,a].corr(centered.loc[ok,b],method='spearman') if nr>=10 and n>=20 and centered.loc[ok,a].nunique()>1 and centered.loc[ok,b].nunique()>1 else np.nan
                rows.append(dict(source_experiment=keys[0],stratum=keys[1],factor=keys[2],state=state,feature_a=a,feature_b=b,N_pairs=n,N_references=nr,rho=rho))
pd.DataFrame(rows).to_csv(OUTPUT/'downsampling_error_correlations.csv',index=False)
print('Results saved to',OUTPUT)


# ===== [markdown cell 18] ========================================
# ## Interpretation and next steps
# - Compare factor 2 from ~20/24 ms to ~40/48 ms first: this is closest to the observed acquisition range. Factors 3–4 are stress tests, often outside the dataset range.
# - Inspect availability especially for alpha (3 supported lags within 0.2 s), five-lag D and temporal descriptors in short coarse windows. A low RMSE on few surviving windows is not evidence of robustness.
# - Common-lag D and alpha compare identical physical lag grids; they do not eliminate finite sampling or differences in the available pairs. Do not compare common-lag normalized errors as if the baseline distributions were identical to those of the original estimators.
# - Downsampling cannot measure actual camera blur or localization errors; results conditional on selected single-segment references. Motion-state labels are unchanged; F2 and state-dependent F3 reliability remains untested.
# - For feature selection use availability, effect size, robust relative deviation and RMSE/IQR across states and lengths, not a single ranking. Keep raw data unchanged.


# ===== [code cell 19] ============================================


# ===== [code cell 20] ============================================


# ===== [code cell 21] ============================================
