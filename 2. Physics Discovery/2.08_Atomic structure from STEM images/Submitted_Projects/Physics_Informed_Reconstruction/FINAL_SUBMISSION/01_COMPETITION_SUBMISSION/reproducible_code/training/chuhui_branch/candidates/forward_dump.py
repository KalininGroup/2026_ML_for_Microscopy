"""For each image: run the frozen B3 pipeline up to its ranked candidate list, take the top-K candidates by B3 rank
that have 3D templates, give each the same B3+H3 height treatment predict.py gives the winner, render each with the
exact simulator and record the forward-image match. No labels are read here.
usage: forward_dump.py MANIFEST.csv OUTDIR [K]"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,csv,json,math,re,hashlib,traceback
from pathlib import Path
from collections import Counter
MAN=Path(sys.argv[1]).resolve();OUT=Path(sys.argv[2]).resolve();K=int(sys.argv[3]) if len(sys.argv)>3 else 10
REPO=Path('/home/chenchuhuihu/hackthon/repo');W=REPO/'runtime'
sys.path[:0]=['/home/chenchuhuihu/hackthon/bench',str(REPO),str(W),str(W/'15_integrated_prediction'),str(W/'00_baseline')]
os.chdir(W)
import numpy as np,pandas as pd
from PIL import Image
import warnings;warnings.filterwarnings('ignore')
from engine import generate_candidates,physical,finish,standard
import pool,joblib
from pool import heights
from build import fold as formula_fold
OOF=os.environ.get('OOF')=='1'
TILES=os.environ.get('TILES')
SAMPLE=os.environ.get('SAMPLE')=='1'
if SAMPLE:
 import pickle,joint_candidate_generator as JCG
 SID={json.loads(l)['hf_id']:json.loads(l)['sample_id'] for l in open('/home/chenchuhuihu/hackthon/data/structures.jsonl')}
 SGRP=lambda sid:int(hashlib.sha256(str(sid).encode()).hexdigest(),16)%3
 H3S={g:joblib.load(f'/home/chenchuhuihu/hackthon/bench/out/h3_sample{g}.joblib') for g in range(3)}
 LIBS={g:pickle.load(open(f'/home/chenchuhuihu/hackthon/bench/out/libs/s{g}.pkl','rb')) for g in range(3)}
 CUR={}
 def _models(f):  # library hides this sample only; priors hide the formula fold (shipped files)
  return LIBS[CUR['g']],pickle.load(open(f'/home/chenchuhuihu/hackthon/repo/runtime/00_baseline/models/priors{f}.pkl','rb'))
 JCG.models=_models
H3F={f:joblib.load(f'/home/chenchuhuihu/hackthon/bench/out/h3_fold{f}.joblib') for f in range(3)} if OOF else None
from forward_check import render,match
from imaging import Cell
def reduce_formula(q):
 c=Counter()
 for a,b in re.findall(r'([A-Z][a-z]?)([0-9]*)',q):c[a]+=int(b or 1)
 g=math.gcd(*c.values());return ''.join(a+str(c[a]//g) for a in sorted(c))
def b3h3(t,hv):
 """Same height construction as pool.query for tag BH3 (B3 heights, then H3 variant 3: scaled z, c=h+v)."""
 h,v,c=hv
 if t['h']<1e-8:h=0.
 z=np.array(t['z'])*t['h0']/max(t['h'],1e-9);h0=t['h0']
 new=z*h/max(h0,1e-9);cc=float(h+v)
 L=np.array(t['L']);frac=np.c_[np.array(t['xy'])%1,(.5+new/cc)%1]
 L,frac=standard(L,frac)
 return dict(lattice=[[float(a),float(b),0] for a,b in L]+[[0,0,cc]],frac=frac.tolist(),elements=t['elements']),L,cc,frac
def one(rid,path,formula):
 im=np.asarray(Image.open(path)).astype(float);q=reduce_formula(formula)
 if SAMPLE:
  g=SGRP(SID[rid]);CUR['g']=g;pool.models,pool.colsH,pool.table,_=H3S[g]
  d=generate_candidates(im,q,config={'oof':True})
 elif OOF:
  f=formula_fold(q);pool.models,pool.colsH,pool.table,_=H3F[f]  # hide this material: fold library + fold H3
  d=generate_candidates(im,q,config={'oof':True})
 else:d=generate_candidates(im,q)
 base,strings=physical(d,-1);raw={json.loads(s)['candidate_id']:json.loads(s) for s in strings};p=finish(pd.DataFrame(base))
 p=p[p.B3_rank.notna()].sort_values('B3_rank')
 p=p[[('z' in raw[j]) for j in p.candidate_id]].head(K)
 hv=dict(zip(p.candidate_id,heights(p)));out=[];cells={};tiles=[];tid=[]
 for r in p.itertuples():
  t=raw[r.candidate_id];s,L,cc,frac=b3h3(t,hv[r.candidate_id])
  # render in the candidate's own image-frame basis (standard() may mirror the basis; z is invisible anyway)
  Li=np.array(t['L'],float);key=np.round(Li,6).tobytes()
  if key not in cells:cells[key]=Cell(im,Li)
  sim=render(Li,cc,frac,t['elements']);m=match(im,Li,sim,cell=cells[key])
  if TILES:
   a=cells[key].y;b=np.roll(cells[key].fold(sim),m['shift'],axis=(0,1));tiles.append(np.stack([(a-a.mean())/max(a.std(),1e-9),(b-b.mean())/max(b.std(),1e-9)]).astype(np.float16));tid.append(int(r.candidate_id))
  out.append(dict(s,candidate_id=int(r.candidate_id),B3_rank=int(r.B3_rank),B3_score=float(r.B3_score) if pd.notna(r.B3_score) else None,R5=float(r.R5),fit_rmse=float(r.rmse),image_term=float(r.image),scatter_term=float(r.scatter),k=int(r.k),fwd_nrmse=m['nrmse'],fwd_pearson=m['pearson']))
 if TILES and tiles:np.savez_compressed(Path(TILES)/(hashlib.sha256(rid.encode()).hexdigest()[:24]+'.npz'),tiles=np.stack(tiles),candidate_id=np.array(tid))
 return dict(id=rid,formula=q,oof=OOF,sample=SAMPLE,fold=formula_fold(q),candidates=out)
if __name__=='__main__':
 OUT.mkdir(parents=True,exist_ok=True)
 for r in csv.DictReader(open(MAN)):
  p=OUT/(hashlib.sha256(r['id'].encode()).hexdigest()[:24]+'.json')
  if p.exists():continue
  try:
   d=one(r['id'],r['image'],r['formula']);p.with_suffix('.tmp').write_text(json.dumps(d));p.with_suffix('.tmp').rename(p);print(r['id'],len(d['candidates']),flush=True)
  except Exception:print('ERR',r['id'],traceback.format_exc()[-500:],flush=True)
