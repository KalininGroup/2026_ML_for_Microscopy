"""Fast route: rebuild frozen-2209-compatible F55 rows from the EXISTING 800 Training candidate pools (no regeneration).
Isolation (outer = sha256(formula)%3 bank, as the original 2209 OOF):
  bank 0 samples: pools in 06ML/10_ML2_candidate_pool/{train,more}, library f0 (excl. bank 0), physics priors0,
                  H3 = Final_Submission/runtime/06_thickness_regression/thickness_regressor.joblib (fit on fold!=0)
  bank 1 samples: pools in 06ML/17_ML3_precision_scale/batch*, library f1, priors1, H3 = 17_ML3/height_f1.joblib (fold!=1)
  F55 layer priors: rebuilt from lib entries outside the sample's bank.
Ranker OOF must then be WITHIN bank (GroupKFold by formula inside bank b), so no structure of bank b reaches any
resource used for bank-b rows. Labels (Cartesian Å / SM normalised) computed after features, kept separate.
Per candidate: B3 top-10 R5 rows with a 3D template, B3+H3 heights, forward render + match, F55, labels.
usage: reuse800.py N WORKER NWORKERS   (N = first N of the 800 manifest order; resumable per sample)"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,gzip,time,hashlib,resource,joblib,csv
from pathlib import Path
import numpy as np,pandas as pd
S=Path(__file__).resolve().parent;sys.path.insert(0,str(S))
import pipeline as PL,feat55 as F,label as LB
from PIL import Image
ROOT=S.parent;T=ROOT.parent;ML=T/'06ML_independent_machine_learning'
OUT=ROOT/'04_oof_candidate_cache/reuse800';OUT.mkdir(parents=True,exist_ok=True)
MAN=T/'Hackathon_2.8_CS_Handoff_v1/02_Data_and_Splits/data_manifest.csv'
def bank(q):return int(hashlib.sha256(q.encode()).hexdigest(),16)%3
DIRS={0:[ML/'10_ML2_candidate_pool/train',ML/'10_ML2_candidate_pool/more'],1:sorted((ML/'17_ML3_precision_scale').glob('batch*'))}
H3={0:PL.RT/'06_thickness_regression/thickness_regressor.joblib',1:ML/'17_ML3_precision_scale/height_f1.joblib'}
def load_index():
    m=pd.read_csv(ML/'18_precision800/training_800_manifest.csv');m['r']=m.groupby('bank').cumcount()
    return m.sort_values(['r','bank']).reset_index(drop=True)  # interleave banks so any prefix is balanced
def sample_rows(i,b):
    for d in DIRS[b]:
        f=pd.read_parquet(d/'frame.parquet',filters=[('sample_id','==',i)])
        if len(f):return d,f
    raise KeyError(i)
def pool_records(d,i,uids):
    out={}
    with gzip.open(d/'pool.jsonl.gz','rt') as fh:
        for l in fh:
            if f'"sample_id":{i},' not in l[:40]:continue
            t=json.loads(l)
            if t['uid'] in uids:out[t['uid']]=t
    return out
def main(n,w,nw):
    man=load_index();ids=list(man.sample_id[:n])[w::nw]
    mani={int(r['sample_id']):r for r in csv.DictReader(open(MAN))};Q=LB.truth()
    lib=F.load_lib();layer={b:F.Priors([a for a in lib.values() if bank(F_formula(a))!=b]) for b in (0,1)}
    h3={b:joblib.load(H3[b]) for b in (0,1)}
    for b in h3:h3[b][0]['ET'].steps[-1][1].n_jobs=1
    log=OUT/f'bench_w{w}.csv';new=not log.exists();fh=open(log,'a',newline='');cw=csv.writer(fh)
    if new:cw.writerow('sample_id bank n_top load_s h3_s render_s feat_s label_s total_s maxrss_MB'.split())
    for i in ids:
        p=OUT/f'{i}.parquet'
        if p.exists():continue
        t0=time.perf_counter();q=mani[i]['formula'];b=bank(q);assert b==int(man.set_index('sample_id').bank[i])
        d,f=sample_rows(i,b);x=f[(f.tag=='R5')&f.B3_rank.notna()].sort_values('B3_rank')
        recs=pool_records(d,i,set(x.uid));x=x[[('z' in recs.get(u,{})) for u in x.uid]].head(10)
        t1=time.perf_counter()
        pool_=PL.pool;pool_.models,pool_.colsH,pool_.table,pool_.med=h3[b];hv=dict(zip(x.uid,pool_.heights(x)))
        t2=time.perf_counter()
        src=MAN.parent/mani[i]['file'];by=src.read_bytes();assert hashlib.sha256(by).hexdigest()==mani[i]['sha256']
        im=np.asarray(Image.open(src),float);cs=[];cells={}
        for r in x.itertuples():
            tt=recs[r.uid];s,cc,frac=PL.b3h3(tt,hv[r.uid]);Li=np.array(tt['L'],float);key=np.round(Li,6).tobytes()
            if key not in cells:cells[key]=PL.Cell(im,Li)
            m=PL.match(im,Li,PL.render(Li,cc,frac,tt['elements']),cell=cells[key])
            cs.append(dict(s,candidate_id=int(r.candidate_id),uid=r.uid,B3_rank=int(r.B3_rank),B3_score=b3score(r,tt),
                R5=float(r.R5),fit_rmse=float(r.rmse),image_term=float(r.image),scatter_term=float(r.scatter),k=int(r.k),fwd_nrmse=m['nrmse'],fwd_pearson=m['pearson']))
        t3=time.perf_counter()
        ft=F.table(cs,layer[b]).reset_index(drop=True);t4=time.perf_counter()
        lab=pd.DataFrame([LB.one(c,Q[i]) for c in cs]).drop(columns=['candidate_id','B3_rank']);t5=time.perf_counter()
        meta=pd.DataFrame(dict(sample_id=i,bank=b,formula=q,uid=[c['uid'] for c in cs],candidate_id=[c['candidate_id'] for c in cs],
                               structure=[json.dumps({k:c[k] for k in ('lattice','frac','elements')}) for c in cs]))
        y=pd.concat([meta,ft,lab.add_prefix('y_')],axis=1);tmp=p.with_suffix('.part');y.to_parquet(tmp,index=False);tmp.replace(p)
        cw.writerow([i,b,len(cs),*[round(v,3) for v in (t1-t0,t2-t1,t3-t2,t4-t3,t5-t4,t5-t0)],round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,1)]);fh.flush()
W=json.load(open(PL.RT/'00_baseline/weights.json'))['weights']
def b3score(r,tt):
    """physical_only.py: B3_score=R5+w[6:8]@(base-[bond,coordination]) when a template exists (verified 2e-8 on Validation)."""
    if 'base' not in tt or pd.isna(r.bond):return None
    return float(r.R5+W[6]*(tt['base'][0]-r.bond)+W[7]*(tt['base'][1]-r.coordination))
def F_formula(a):return ''.join(e+str(a['names'].count(e)//a['k']) for e in sorted(a['elements'].values()))
if __name__=='__main__':main(*map(int,sys.argv[1:4]))
