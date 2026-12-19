import sys,zipfile,io,json,hashlib
from pathlib import Path
# Usage: python reviewer_dev_check.py /path/to/project
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
sys.path[:0]=[str(root/'scripts'),str(root)]
import audit_data as a
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from scipy.stats import rankdata, binomtest
from sklearn.model_selection import KFold
# Use the original archive if present; otherwise the read-only extracted data.
z=zipfile.ZipFile(root/'data.zip') if (root/'data.zip').exists() else None
read_raw=lambda n: z.read('data/'+n) if z else (root/'data'/n).read_bytes()
summary_path=root/'reports'/'data_audit_summary.json'
if not summary_path.exists(): summary_path=root/'data_audit_summary.json'
s=json.loads(summary_path.read_text())
print('hashes match:',sum(hashlib.sha256(read_raw(n)).hexdigest()==v['sha256'] for n,v in s['inventory'].items()),'/',len(s['inventory']))
P={};Y={}
for n in s['inventory']:
 if n.endswith('.pkl'):
  tr=a.RestrictedUnpickler(io.BytesIO(read_raw(n))).load(); key=a.trace_name(n)
  P[key]=np.array([tr[t]['patches'] for t in range(100)])
  if key!='gpt2':Y[key]=np.array([tr[t]['selected_candidate'] for t in range(70)])
print('A identity',all(np.array_equal(P[k],P['gpt0']) for k in P if k!='gpt2'),'B matching sets',sum(np.array_equal(x,y) for x,y in zip(P['gpt0'],P['gpt2'])))
F=a.basic_features(P['gpt0'][:70]);X=np.stack(list(F.values()),axis=-1)
print('agreement',sum(Y['gpt0']==Y['gpt1']),'P0',.95**70)
for k in ['gpt0','gpt1','simulated0','simulated1','simulated2']:
 print(k,[(f,round(((rankdata(v,axis=1)-1)/19)[np.arange(70),Y[k]].mean(),4),int(sum(v.argmax(1)==Y[k])),int(sum(v.argmin(1)==Y[k]))) for f,v in F.items()])
# Paired sign-flip test on a prespecified illustration (Laplacian rank, selected on DEV already).
r=(rankdata(F['laplacian_var'],axis=1)-1)/19
D=r[np.arange(70),Y['gpt0']]-r[np.arange(70),Y['gpt1']]
rng=np.random.default_rng(42); null=(rng.choice([-1,1],(100000,70))*D).mean(1)
print('paired rank diff',D.mean(),'permutation p (exploratory)',(1+sum(abs(null)>=abs(D.mean())))/(1+len(null)))
# Fixed ridge, common scaling and grouped 5-fold splits. A descriptive sanity check, no tuning.
y=np.stack([Y['gpt0'],Y['gpt1']]); predictions={k:np.zeros((2,70,20)) for k in ['shared','partial','separate']}
for tr,te in KFold(5,shuffle=True,random_state=42).split(X):
 m=X[tr].mean((0,1));sd=X[tr].std((0,1)); x=(X-m)/sd
 for mode in predictions:
  n=4 if mode=='shared' else 8
  def loss(w):
   if mode=='shared': b=np.stack([w,w]); reg=.5*np.sum(w*w)
   elif mode=='partial': b=np.stack([w[:4]+w[4:],w[:4]-w[4:]]);reg=.5*np.sum(w[:4]**2)+2*np.sum(w[4:]**2)
   else: b=w.reshape(2,4);reg=.5*np.sum(w*w)
   u=np.einsum('tcf,af->atc',x[tr],b); return (logsumexp(u,axis=2)-np.take_along_axis(u,y[:,tr,None],axis=2)[:,:,0]).sum()+reg
  w=minimize(loss,np.zeros(n),method='BFGS').x
  b=np.stack([w,w]) if mode=='shared' else (np.stack([w[:4]+w[4:],w[:4]-w[4:]]) if mode=='partial' else w.reshape(2,4))
  u=np.einsum('tcf,af->atc',x[te],b);predictions[mode][:,te]=u-logsumexp(u,axis=2,keepdims=True)
for mode,p in predictions.items():
 print(mode,'acc',np.mean(p.argmax(2)==y,axis=1),'LL',np.take_along_axis(p,y[:,:,None],axis=2)[:,:,0].mean(1))
