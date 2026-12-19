"""Independent implementation of the 55 picker features of LightGBM 2209 ("F55").
Formulas recovered from Chuhui_Integration_Audit/source/chuhui/picker_lgbm/picker_data.py (feats, sigs, layers,
PRI) and picker_train.py (prep: *_d1/*_dmin, rank_in); candidate construction from candidates/forward_dump.py
(b3h3, top-K by B3 rank with 3D template, render+match). The layer-order prior counts are built from an explicit
library subset, so each fold can exclude its held-out formulas. No normalisation, no imputation: LightGBM handles
NaN natively (B3_score may be None -> NaN). Feature order = frozen model feature_name()."""
import json,sys
from collections import Counter
from pathlib import Path
import numpy as np,pandas as pd
T=Path(__file__).resolve().parents[2]
RT=T/'Final_Submission/runtime'
P=pd.read_csv(RT/'00_baseline/element_properties_complete.csv').set_index('element')
COL=P.Column.to_dict();ZZ=P.Z.to_dict();EN=P.Electronegativity.to_dict();RAD=P.covalent_A.to_dict()
FEATURES=json.load(open(T/'Phase_IX_Precision_Refined_LightGBM/00_frozen_baseline/features.json'))
RAW=['B3_rank','B3_score','R5','fit_rmse','image_term','scatter_term','k','fwd_nrmse','fwd_pearson']
DIFF=['fwd_nrmse','fit_rmse','B3_score','R5','image_term','h','p_sig_el','p_sig_col','cnt_sig_col']
def layers(z,el,tol=.3):
    o=np.argsort(z);out=[];last=None
    for i in o:
        if last is None or z[i]-last>tol:out.append([])
        out[-1].append(el[i]);last=z[i]
    return [sorted(x) for x in out]
def sigs(z,el):
    L=layers(np.asarray(z,float),el)
    se=tuple('-'.join(x) for x in L);sc=tuple('-'.join(str(int(COL[e])) for e in x) for x in L)
    return min(se,se[::-1]),min(sc,sc[::-1]),L
def ms(el):return tuple(sorted(Counter(int(COL[e]) for e in set(el)).items()))
def load_lib():return json.load(open(RT/'00_baseline/lib.json'))
class Priors:
    """Layer-signature / element-set counts from the given library entries (dict values of lib.json)."""
    def __init__(self,entries):
        self.se,self.sc,self.me,self.mc=Counter(),Counter(),Counter(),Counter();self.n=0
        for a in entries:
            s1,s2,_=sigs(a['z_centered'],a['names']);self.se[s1]+=1;self.sc[s2]+=1
            self.me[tuple(sorted(set(a['names'])))]+=1;self.mc[ms(a['names'])]+=1;self.n+=1
def feats(c,pr):
    el=c['elements'];Lt=np.array(c['lattice']);cc=Lt[2][2];z=np.array(c['frac'])[:,2]*cc;z=z-z.mean()
    s_el,s_col,L=sigs(z,el);top,bot=L[-1],L[0];outer=top+bot;mid=L[len(L)//2]
    fz=lambda xs,d:float(np.mean([d[e] for e in xs]));allel=sorted(set(el))
    r=dict(h=float(np.ptp(z)),c=float(cc),n_layers=len(L),flat=float(np.ptp(z)<.3),n_atoms=len(el),
     outer_Z=fz(outer,ZZ),outer_EN=fz(outer,EN),outer_rad=fz(outer,RAD),outer_col=fz(outer,COL),
     inner_Z=fz(mid,ZZ),inner_EN=fz(mid,EN),inner_col=fz(mid,COL),
     outer_EN_minus_mean=fz(outer,EN)-fz(el,EN),outer_Z_minus_mean=fz(outer,ZZ)-fz(el,ZZ),outer_rad_minus_mean=fz(outer,RAD)-fz(el,RAD),
     sym_outer=float(sorted(top)==sorted(bot)),outer_halogen=float(np.mean([COL[e]==17 for e in outer])),outer_chalc=float(np.mean([COL[e]==16 for e in outer])),
     n_el=len(allel),mean_Z=fz(el,ZZ),mean_EN=fz(el,EN),
     cnt_sig_el=pr.se[s_el],cnt_sig_col=pr.sc[s_col],cnt_set_el=pr.me[tuple(allel)],cnt_set_col=pr.mc[ms(el)])
    r['p_sig_el']=(r['cnt_sig_el']+.1)/(r['cnt_set_el']+1);r['p_sig_col']=(r['cnt_sig_col']+.1)/(r['cnt_set_col']+1)
    return r
def base_frame(cands,pr):
    """Per-candidate F55 inputs without group deltas (RAW + feats). fwd_* may be NaN if not rendered."""
    return pd.DataFrame([dict({k:c.get(k,np.nan) for k in RAW},**feats(c,pr)) for c in cands]).astype({'B3_score':float,'fwd_nrmse':float,'fwd_pearson':float})
def add_deltas(d,K,by='sample_id'):
    """Group deltas over each query's first K candidates by B3_rank (K=10 reproduces F55 exactly). Rows beyond K dropped.
    For K>10 this is a NEW feature version (F55-K), never to be fed to the frozen 2209 booster."""
    d=d.sort_values([by,'B3_rank'],kind='stable');d=d[d.groupby(by).cumcount()<K].copy();g=d.groupby(by)
    for k in DIFF:d[k+'_d1']=d[k]-g[k].transform('first');d[k+'_dmin']=d[k]-g[k].transform('min')
    d['rank_in']=d.B3_rank;return d
def table(cands,pr):
    """cands: one query's candidates (each with lattice/frac/elements and RAW keys). Group deltas are taken within
    the candidates given (the frozen model saw groups of <=10 sorted by B3_rank)."""
    d=pd.DataFrame([dict({k:c[k] for k in RAW},**feats(c,pr)) for c in cands]).astype({'B3_score':float})
    d=d.sort_values('B3_rank',kind='stable')
    for k in DIFF:d[k+'_d1']=d[k]-d[k].iloc[0];d[k+'_dmin']=d[k]-d[k].min()
    d['rank_in']=d.B3_rank
    return d[FEATURES]
