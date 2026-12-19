"""Only detection rows enter the two queues. Seal all fields before scoring."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from base import *
from sources import fields,raw_edges
from geometry import bottleneck
import matching
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
models=['unet','starter']
sets=['dev','synthetic','experimental','wei','blur']
P=['contract','absolute','short','rawshort','weak','shuffle']
Q=['weighted','exclusive','nearest','low','high','four','random']
def seed(name):
 return int.from_bytes(hashlib.sha256(('118/'+name).encode()).digest()[:8],'little')
def one(ds,tag,name,A,B):
 e=raw_edges(ds,A)
 n=len(e)
 assert np.isfinite(A).all() and np.isfinite(B).all()
 tie=np.arange(n)
 rng=np.random.default_rng(seed(ds+'/'+tag+'/'+name))
 tie1=rng.permutation(n)
 tie2=rng.permutation(n)
 def rank(pool,score,k,t=tie):
  ix=np.flatnonzero(pool)
  if not len(ix):return np.empty(0,np.int32)
  return ix[np.lexsort((t[ix],-score[ix]))][:k].astype(np.int32)
 D,near,_=bottleneck(A[:,:2],B[:,:2],e)
 conf=A[e,2].min(1) if n else np.empty(0)
 assert (conf>=0).all()and(conf<=1+1e-6).all()
 allpairs=np.ones(n,dtype=bool)
 k=min(n,10)
 scores={'weighted':conf*np.minimum(1,D/4),'exclusive':D,'nearest':near,'low':-conf,'high':conf,
  'four':conf+2*(near>4.),'random':tie2}
 q={m:rank(allpairs,scores[m],k)for m in Q}
 link=np.full(len(A),-1,dtype=np.int32)
 if len(A)and len(B):
  ix,d=matching.match(A[:,:2],B[:,:2],1.,force=True)
  link[ix[:,0]]=ix[:,1]
  assert len(ix)==len(np.unique(ix[:,1]))==len(np.unique(ix[:,0]))
  assert np.all(d<=1.)
 linked=(link[e]>=0).all(1)
 length=np.linalg.norm(A[e[:,0],:2]-A[e[:,1],:2],axis=1)
 change=np.full(n,np.nan)
 u,v=link[e[linked]].T
 change[linked]=np.linalg.norm(B[u,:2]-B[v,:2],axis=1)-length[linked]
 assert np.all(np.abs(change[linked])<=2+1e-8)
 eligible=linked&(np.abs(change)>=.5)
 flags=linked&(change<=-.5)
 budget=int(flags.sum())
 controls={'absolute':np.abs(change),'short':-length,'weak':-conf,'shuffle':tie1}
 p={'contract':np.flatnonzero(flags)}
 for m,s in controls.items():p[m]=rank(eligible,s,budget)
 p['rawshort']=rank(allpairs,-length,budget)
 assert all(len(v)==budget and len(set(v))==budget and (name=='rawshort' or np.all(eligible[v])) for name,v in p.items())
 assert all(len(v)==k and len(set(v))==k for v in q.values())
 # Store one selection bit per method. No claim that a selected pair is supported.
 pm=np.zeros(n,np.uint16)
 qm=np.zeros(n,np.uint16)
 for i,m in enumerate(P):pm[p[m]]|=1<<i
 for i,m in enumerate(Q):qm[q[m]]|=1<<i
 return dict(e=e,link=link[e],change=change,pm=pm,qm=qm,D=D,near=near,
             conf=conf,length=length)
def make(ds,tag):
 f=out/ds/(tag+'-predictions.npz')
 f.parent.mkdir(exist_ok=True,parents=True)
 seq=collections.defaultdict(list)
 cuts=[0];names=[]
 matching.log.clear()
 for name,g,A,B in fields(ds,tag):
  r=one(ds,tag,name,A,B)
  for k,v in r.items():seq[k].append(v)
  names.append(name)
  cuts.append(cuts[-1]+len(r['e']))
 with f.open('xb') as s:np.savez_compressed(s,cuts=np.array(cuts),names=np.array(names),**{k:np.concatenate(v) for k,v in seq.items()})
 return dict(file=f.relative_to(out).as_posix(),sha=sha(f),frames=len(names),ties=sum(z.get('tied_components_if_split',0) for z in matching.log))
def predict(external):
 key=lock()
 start=stamp()
 receipt='external-seal.json' if external else 'predictions-seal.json'
 r=[]
 for ds in (['bfo'] if external else sets):
  for tag in models:
   r.append(make(ds,tag))
   print(stamp(),ds,tag,len(r),flush=True)
 put(out/receipt,dict(lock=key,start=start,finished=stamp(),results=r))
if __name__=='__main__':predict('--external' in sys.argv)
