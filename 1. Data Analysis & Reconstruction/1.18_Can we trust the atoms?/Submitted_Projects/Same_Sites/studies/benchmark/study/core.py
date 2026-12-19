import os
for tag in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[tag]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import math,csv,datetime,hashlib,time,sys,json,io
import numpy as np
from collections import Counter,defaultdict
root=Path(__file__).parent.resolve()
ev=root.parent/'evidence';out=root/'results';cache=root.parent/'cache'
sys.path.insert(0,str(root))
if not __debug__:raise SystemExit('Run with assertions enabled.')
from detector import digest,locate,edges,features
from matching import match
import matching
from atoms_challenge import metrics
def now():return datetime.datetime.now().astimezone().isoformat()
def get(p):return json.loads(Path(p).read_bytes())
def put(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(d,indent=2,allow_nan=False,ensure_ascii=False,default=lambda t:t.item())+'\n',encoding='utf8')
def table(p,rr):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf8',newline='')as f:
  cw=csv.DictWriter(f,fieldnames=rr[0]);cw.writeheader();cw.writerows(rr)
def rows(p):
 with p.open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
def records(ds):return [r for r in rows(root/'index.csv')if r['dataset']==ds]
def case(r,field='image'):
 with np.load(ev/r['file'],allow_pickle=False)as z:x=z[field]
 key='input_hash'if field=='image'else'reference_hash'
 assert hashlib.sha256(x.tobytes()).hexdigest()==r[key],r['image_id']
 return x.astype(float)
def ratio(a,b):return float(a/b)if b else None
def check():
 manifest=get(root/'lock.json')
 for f,sha in manifest['files'].items():assert digest(root/f)==sha,f
 return digest(root/'lock.json')
def xy(v):return np.array(v,float).reshape(-1,2)
def align(pred,ref,r=2.):
 pairs,dist=match(pred,ref,r)
 ids=np.full(len(ref),-1,int);err=np.full(len(ref),np.nan)
 ids[pairs[:,1]]=pairs[:,0];err[pairs[:,1]]=dist
 return ids,err
def analyze(A,B,y,edge,r=2.):
 n=len(y);ix,dx=align(A,y,r);iy,dy=align(B,y,r)
 x,z=ix>=0,iy>=0
 sel=x&z;d0=x[edge].all(1);d1=z[edge].all(1);same=d0&d1
 length=np.linalg.norm(y[edge[:,0]]-y[edge[:,1]],axis=1)
 ans=dict(refs=n,both=int(sel.sum()),raw_only=int((x&~z).sum()),smooth_only=int((z&~x).sum()),neither=int((~(x|z)).sum()),
  edges=len(edge),shared_edges=int(same.sum()),lost=int((d0&~d1).sum()),gained=int((~d0&d1).sum()))
 for name,points,indices,error,mask,valid in [('raw',A,ix,dx,x,d0),('smooth',B,iy,dy,z,d1)]:
  l=indices[edge[valid]]
  bias=np.full(len(edge),np.nan)
  bias[valid]=np.linalg.norm(points[l[:,0]]-points[l[:,1]],axis=1)-length[valid]
  count=len(points);tp=int(mask.sum());fp=count-tp;fn=n-tp
  den=tp*2+fp+fn
  vals=dict(n=count,tp=tp,fp=fp,fn=fn,precision=tp/count if count else float(n==0),recall=tp/n if n else 1.,
    f1=2*tp/den if den else 1.,matched_distance_sum_px=float(error[mask].sum()),mean_error_px=ratio(error[mask].sum(),tp),median_error_px=float(np.median(error[mask]))if tp else None,
    site_sum=float(error[sel].sum()),edges=int(valid.sum()),edge_sum=float(np.abs(bias[same]).sum()),signed_sum=float(bias[same].sum()))
  ans.update({name+'_'+k:v for k,v in vals.items()})
 ans['loss']=ratio(ans['lost'],ans['raw_edges'])
 ans['pass_f1']=int(ans['smooth_f1']>=.8)
 ans['usable']=int(ans['pass_f1']and ans['raw_edges']>0 and 10*ans['lost']<ans['raw_edges'])
 ans['severe']=int(10*ans['lost']>=ans['raw_edges']) if ans['raw_edges'] else None
 return ans,ix,iy
