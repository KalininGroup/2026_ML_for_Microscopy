"""Learned candidate picker (LightGBM lambdarank), trained on the full HF train split.
For one image: take the B3 top-10 candidates, give each the B3+H3 heights, score its forward-image
match, describe it with image-fit + chemistry (layer order) features, and return the candidate the
model ranks highest. Uses only the image, the formula and the training library (no labels).
Evaluation: 10% formula holdout 0.0417 (old pick 0.0939); official test 0.0377 (old pick 0.0854)."""
import json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd,joblib
from engine import generate_candidates,physical,finish,standard
from pool import heights
from forward_check import render,match
from imaging import Cell
HERE=Path(__file__).resolve().parent;B=HERE.parent/'00_baseline'
MODEL,F=joblib.load(HERE/'picker_lgbm_full.joblib');MODEL.params['num_threads']=1
P=pd.read_csv(B/'element_properties_complete.csv').set_index('element')
COL=P.Column.to_dict();ZZ=P.Z.to_dict();EN=P.Electronegativity.to_dict();RAD=P.covalent_A.to_dict()
K=10
# ---- candidate generation: identical to bench/forward_dump.py (full library, standard H3) ----
def b3h3(t,hv):
 h,v,c=hv
 if t['h']<1e-8:h=0.
 z=np.array(t['z'])*t['h0']/max(t['h'],1e-9);h0=t['h0']
 new=z*h/max(h0,1e-9);cc=float(h+v)
 L=np.array(t['L']);frac=np.c_[np.array(t['xy'])%1,(.5+new/cc)%1]
 L,frac=standard(L,frac)
 return dict(lattice=[[float(a),float(b),0] for a,b in L]+[[0,0,cc]],frac=frac.tolist(),elements=t['elements']),cc,frac
def candidates(im,q):
 d=generate_candidates(im,q);base,strings=physical(d,-1);raw={json.loads(s)['candidate_id']:json.loads(s) for s in strings};p=finish(pd.DataFrame(base))
 p=p[p.B3_rank.notna()].sort_values('B3_rank');p=p[[('z' in raw[j]) for j in p.candidate_id]].head(K)
 hv=dict(zip(p.candidate_id,heights(p)));out=[];cells={}
 for r in p.itertuples():
  t=raw[r.candidate_id];s,cc,frac=b3h3(t,hv[r.candidate_id])
  Li=np.array(t['L'],float);key=np.round(Li,6).tobytes()
  if key not in cells:cells[key]=Cell(im,Li)
  m=match(im,Li,render(Li,cc,frac,t['elements']),cell=cells[key])
  out.append(dict(s,candidate_id=int(r.candidate_id),uid=t.get('uid'),B3_rank=int(r.B3_rank),B3_score=float(r.B3_score) if pd.notna(r.B3_score) else None,R5=float(r.R5),fit_rmse=float(r.rmse),image_term=float(r.image),scatter_term=float(r.scatter),k=int(r.k),fwd_nrmse=m['nrmse'],fwd_pearson=m['pearson']))
 return out
# ---- features: identical to bench/picker_data.py (prior counts from the full training library) ----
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
_lib=json.load(open(B/'lib.json'));SE,SC,ME,MC=Counter(),Counter(),Counter(),Counter()
for a in _lib.values():
 s1,s2,_=sigs(a['z_centered'],a['names']);SE[s1]+=1;SC[s2]+=1;ME[tuple(sorted(set(a['names'])))]+=1;MC[ms(a['names'])]+=1
del _lib
def feats(c):
 el=c['elements'];Lt=np.array(c['lattice']);cc=Lt[2][2];z=np.array(c['frac'])[:,2]*cc;z=z-z.mean()
 s_el,s_col,L=sigs(z,el);top,bot=L[-1],L[0];outer=top+bot;mid=L[len(L)//2]
 fz=lambda xs,d:float(np.mean([d[e] for e in xs]));allel=sorted(set(el))
 r=dict(h=float(np.ptp(z)),c=float(cc),n_layers=len(L),flat=float(np.ptp(z)<.3),n_atoms=len(el),
  outer_Z=fz(outer,ZZ),outer_EN=fz(outer,EN),outer_rad=fz(outer,RAD),outer_col=fz(outer,COL),
  inner_Z=fz(mid,ZZ),inner_EN=fz(mid,EN),inner_col=fz(mid,COL),
  outer_EN_minus_mean=fz(outer,EN)-fz(el,EN),outer_Z_minus_mean=fz(outer,ZZ)-fz(el,ZZ),outer_rad_minus_mean=fz(outer,RAD)-fz(el,RAD),
  sym_outer=float(sorted(top)==sorted(bot)),outer_halogen=float(np.mean([COL[e]==17 for e in outer])),outer_chalc=float(np.mean([COL[e]==16 for e in outer])),
  n_el=len(allel),mean_Z=fz(el,ZZ),mean_EN=fz(el,EN),
  cnt_sig_el=SE[s_el],cnt_sig_col=SC[s_col],cnt_set_el=ME[tuple(allel)],cnt_set_col=MC[ms(el)])
 r['p_sig_el']=(r['cnt_sig_el']+.1)/(r['cnt_set_el']+1);r['p_sig_col']=(r['cnt_sig_col']+.1)/(r['cnt_set_col']+1)
 return r
def table(cands):
 d=pd.DataFrame([dict({k:c[k] for k in ['B3_rank','B3_score','R5','fit_rmse','image_term','scatter_term','k','fwd_nrmse','fwd_pearson']},**feats(c)) for c in cands])
 d=d.sort_values('B3_rank')
 for k in ['fwd_nrmse','fit_rmse','B3_score','R5','image_term','h','p_sig_el','p_sig_col','cnt_sig_col']:
  d[k+'_d1']=d[k]-d[k].iloc[0];d[k+'_dmin']=d[k]-d[k].min()
 d['rank_in']=d.B3_rank
 return d
def ranked(im,q):
 """candidates sorted best-first by the learned picker"""
 cands=candidates(im,q)
 if not cands:return []
 d=table(cands);d['s']=MODEL.predict(d[F],num_threads=1)
 return [cands[i] for i in d.sort_values('s',ascending=False,kind='stable').index]
