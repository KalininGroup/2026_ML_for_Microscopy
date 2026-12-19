"""Turn candidate dumps into a feature table with labels for the learned picker.
usage: picker_data.py DUMPDIR TRUTH.jsonl OUT.parquet [oof]
 - one row per candidate (top 10 per image)
 - label rms = official StructureMatcher rms vs truth (NaN = no match)
 - 'oof': chemistry prior counts exclude the image's own formula fold (training images);
   otherwise the full training library is used (validation / test images, like at prediction time)."""
import os,sys,json,re
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from collections import Counter
from multiprocessing import Pool
import numpy as np,pandas as pd
import warnings;warnings.filterwarnings('ignore')
B='/home/chenchuhuihu/hackthon/repo/runtime/00_baseline'
sys.path.insert(0,'/home/chenchuhuihu/hackthon/bench')
from official_score import target,pred
from pymatgen.analysis.structure_matcher import StructureMatcher
M=StructureMatcher(stol=0.5,angle_tol=10,ltol=0.3)
P=pd.read_csv(B+'/element_properties_complete.csv').set_index('element')
COL=P.Column.to_dict();ZZ=P.Z.to_dict();EN=P.Electronegativity.to_dict();RAD=P.covalent_A.to_dict()
import hashlib
MODE=sys.argv[4] if len(sys.argv)>4 else ''
SIDS={json.loads(l)['hf_id']:json.loads(l)['sample_id'] for l in open('/home/chenchuhuihu/hackthon/data/structures.jsonl')}
def fold(q):return int(hashlib.sha256(q.encode()).hexdigest(),16)%3
def lformula(a):return ''.join(e+str(a['names'].count(e)//a['k']) for e in sorted(a['elements'].values()))

def layers(z,el,tol=.3):
 """group atoms into height layers; return list of sorted element lists, bottom to top"""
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

# chemistry priors from the training library, per fold (3 = all)
lib=json.load(open(B+'/lib.json'))
def sgroup(sid):return int(hashlib.sha256(str(sid).encode()).hexdigest(),16)%3
PRI={}
for f in range(4):
 se,sc,me,mc=Counter(),Counter(),Counter(),Counter()
 for a in lib.values():
  if f<3 and fold(lformula(a))==f:continue
 PRI[f]=None
for f in range(4):
 se,sc,me,mc=Counter(),Counter(),Counter(),Counter()
 for a in lib.values():
  if f<3 and (sgroup(a['sid']) if MODE=='sample' else fold(lformula(a)))==f:continue
  s1,s2,_=sigs(a['z_centered'],a['names']);se[s1]+=1;sc[s2]+=1
  me[tuple(sorted(set(a['names'])))]+=1;mc[ms(a['names'])]+=1
 PRI[f]=(se,sc,me,mc)

def feats(c,f):
 el=c['elements'];Lt=np.array(c['lattice']);cc=Lt[2][2];z=np.array(c['frac'])[:,2]*cc;z=z-z.mean()
 # unwrap: candidates are centered at .5 so no wrap issues expected
 s_el,s_col,L=sigs(z,el);se,sc,me,mc=PRI[f]
 top,bot=L[-1],L[0];outer=top+bot;mid=L[len(L)//2]
 fz=lambda xs,d:float(np.mean([d[e] for e in xs]))
 allel=sorted(set(el))
 r=dict(h=float(np.ptp(z)),c=float(cc),n_layers=len(L),flat=float(np.ptp(z)<.3),n_atoms=len(el),
  outer_Z=fz(outer,ZZ),outer_EN=fz(outer,EN),outer_rad=fz(outer,RAD),outer_col=fz(outer,COL),
  inner_Z=fz(mid,ZZ),inner_EN=fz(mid,EN),inner_col=fz(mid,COL),
  outer_EN_minus_mean=fz(outer,EN)-fz(el,EN),outer_Z_minus_mean=fz(outer,ZZ)-fz(el,ZZ),outer_rad_minus_mean=fz(outer,RAD)-fz(el,RAD),
  sym_outer=float(sorted(top)==sorted(bot)),outer_halogen=float(np.mean([COL[e]==17 for e in outer])),outer_chalc=float(np.mean([COL[e]==16 for e in outer])),
  n_el=len(allel),mean_Z=fz(el,ZZ),mean_EN=fz(el,EN),
  cnt_sig_el=se[s_el],cnt_sig_col=sc[s_col],cnt_set_el=me[tuple(allel)],cnt_set_col=mc[ms(el)])
 r['p_sig_el']=(r['cnt_sig_el']+.1)/(r['cnt_set_el']+1);r['p_sig_col']=(r['cnt_sig_col']+.1)/(r['cnt_set_col']+1)
 return r

def one(args):
 path,truth,oof=args;d=json.load(open(path));f=(sgroup(SIDS[d['id']]) if MODE=='sample' else fold(d['formula'])) if oof else 3
 tg=target(truth[d['id']]);rows=[]
 for c in d['candidates']:
  try:r=M.get_rms_dist(pred(c),tg);r=None if r is None else float(r[0])
  except Exception:r=None
  row=dict(id=d['id'],fold=f,**{k:c[k] for k in ['candidate_id','B3_rank','B3_score','R5','fit_rmse','image_term','scatter_term','k','fwd_nrmse','fwd_pearson']},rms=r)
  row.update(feats(c,f));rows.append(row)
 return rows
if __name__=='__main__':
 D,T,O=sys.argv[1:4];oof=len(sys.argv)>4 and sys.argv[4] in ('oof','sample')
 truth={s['hf_id']:s for s in map(json.loads,open(T))}
 files=sorted(Path(D).glob('*.json'))
 with Pool(200) as p:rows=[r for rr in p.map(one,[(str(x),truth,oof) for x in files],chunksize=2) for r in rr]
 df=pd.DataFrame(rows);df.to_parquet(O);print(O,len(df),'rows',df.id.nunique(),'images')
