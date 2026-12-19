"""Supervision labels for generated Training candidates. Runs only after generation files are written (labels never
feed back into generation). Two metrics kept strictly apart:
  Cartesian (Å): frozen cartesian.py score(): finite integer re-basing, global alignment, common z sign,
     same-element one-to-one assignment. rms/xy/dz only if an assignment exists (comparable=lattice+count ok);
     matched = c error <5% and max site <=0.25 Å; hit = matched and rms<0.1 (strict criterion).
  SM (dimensionless): pymatgen StructureMatcher(stol=.5,angle_tol=10,ltol=.3).get_rms_dist()[0], normalised by
     (V/N)^(1/3); None = no SM match. This is what the frozen 2209 relevance grades used. Never reported as Å.
usage: label.py N  (labels the first N samples of stage order that have complete generation files)"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,gzip,time,resource,warnings
from pathlib import Path
import numpy as np,pandas as pd
warnings.filterwarnings('ignore')
S=Path(__file__).resolve().parent;sys.path.insert(0,str(S))
import stage
ROOT=S.parent;T=ROOT.parent;RT=T/'Final_Submission/runtime';OUT=ROOT/'06_cartesian_labels/per_version';OUT.mkdir(parents=True,exist_ok=True)
o=os.getcwd();os.chdir(RT);sys.path[:0]=[str(RT),str(RT/'10_ML2_candidate_pool')]
import cartesian as C
os.chdir(o)
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
SM=StructureMatcher(stol=.5,angle_tol=10,ltol=.3)
def truth():
    d={}
    for l in open(T/'Hackathon_2.8_CS_Handoff_v1/02_Data_and_Splits/structures/train.jsonl'):
        a=json.loads(l)['raw'];d[int(a['sid'])]=a
    return d
def one(c,q):
    L=np.array(c['lattice']);f=np.array(c['frac']);h=L[2,2]
    t=dict(valid=True,L=L[:2,:2],xy=f[:,:2],z=(f[:,2]-.5)*h,c=h,elements=c['elements'])
    t0=time.perf_counter();r=C.score(t,q);tc=time.perf_counter()-t0
    t0=time.perf_counter()
    try:s=SM.get_rms_dist(Structure(L,c['elements'],f),Structure(q['L_A'],q['Z'],q['frac']));s=None if s is None else float(s[0])
    except Exception:s=None
    ts=time.perf_counter()-t0
    rms=r.get('rms');n=len(q['Z'])
    return dict(candidate_id=c['candidate_id'],B3_rank=c['B3_rank'],n_atoms_true=n,n_atoms_pred=len(c['elements']),
        lattice_ok=r['lattice'],comparable=r['comparable'],registered=int(rms is not None),matched=r['matched'],hit=r['hit'],
        rms=rms,rms2=None if rms is None else rms*rms,xy=r.get('xy'),dz=r.get('dz'),max_site=r.get('max_site'),
        raw_a=r['raw_a'],eq_a=r['eq_a'],ce=r.get('ce'),sm=s,sm_matched=int(s is not None),
        large05=None if rms is None else int(rms>.5),large1=None if rms is None else int(rms>1),t_cart=tc,t_sm=ts)
def main(n):
    Q=truth();rows=[];t=time.time()
    for i in stage.order()[:n]:
        m=int(stage.FOLDS.fold5[i])
        for ex in stage.versions(m):
            src=stage.GEN/f'{i}_{stage.vtag(ex)}.json.gz';dst=OUT/f'{i}_{stage.vtag(ex)}.parquet'
            if dst.exists() or not src.exists():continue
            d=json.loads(gzip.decompress(src.read_bytes()))
            x=pd.DataFrame([one(c,Q[i]) for c in d['candidates']]);x.insert(0,'version',stage.vtag(ex));x.insert(0,'sample_id',i)
            tmp=dst.with_suffix('.part');x.to_parquet(tmp,index=False);tmp.replace(dst)
        print(i,round(time.time()-t),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
