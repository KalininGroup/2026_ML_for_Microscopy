"""Independent exports audit. Recompute cardinalities via KD-tree queries and reverse orientation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
from infer import load_block,block_at
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix
def cardinality(x,y,tol=2.):
 if not len(x)or not len(y):return 0
 adj=cKDTree(x).query_ball_point(y,tol)
 ptr=np.cumsum([0]+[len(v)for v in adj])
 graph=csr_matrix((np.ones(int(ptr[-1]),np.uint8),np.asarray([i for v in adj for i in v],int),ptr),shape=(len(y),len(x)))
 return int((maximum_bipartite_matching(graph,perm_type='row')>=0).sum())
def reference(y):
 if len(y)<2:return set()
 tree=cKDTree(y);nearest=tree.query(y,k=2)[0][:,1]
 pairs=set()
 for j,v in enumerate(tree.query_ball_point(y,nearest+1.e-9)):
  dist={k:float(np.sqrt((y[j,0]-y[k,0])**2+(y[j,1]-y[k,1])**2))for k in v if k!=j}
  low=min(dist.values())
  pairs.update(tuple(sorted((k,j))) for k,d in dist.items()if d==low)
 return pairs
def checkds(ds):
 folder=out/ds;info=records(ds)
 truth=get(folder/'measurements.json')
 if ds!='dev':
  verdict=get(folder/'seal.json')
  assert get(out/'trained.json')['at']<=get(folder/'inference.json')['start']<=verdict['at']<=get(folder/'scores.json')['started']
  for key,f in [('selected','selected.json'),('prediction_sha','ranking.json'),('inference','inference.json')]:assert verdict[key]==digest(folder/f)
  picks=get(folder/'selected.json')
  table0=rows(folder/'queue.csv')
  meta=get(folder/'ranking.json')
 with np.load(folder/'assignments.npz',allow_pickle=False)as f:ids,offsets=f['pairs'],f['offsets']
 blocks=[load_block(ds,t)for t in ('unet','starter')]
 offsets0=[];swaps=[];checked=0;actual=0;reverse=0
 for i,r in enumerate(info):
  y=case(r,'xy');edges0=reference(y)
  for j,block in enumerate(blocks):
   a,b=block_at(block,i)
   index=i*2+j
   ra,rb=ids[offsets[index]:offsets[index+1]].T
   row=truth[index]
   assert row['image_id']==r['image_id'] and row['edges']==len(edges0)
   for label,x,t in [('raw',a,ra),('smooth',b,rb)]:
    ok=t>=0;m=int(ok.sum())
    assert len(set(t[ok]))==m==cardinality(x[:,:2],y)==row[label+'_tp']
    dx=x[t[ok],:2]-y[ok]
    err=np.linalg.norm(dx,axis=1)
    assert (err<=2.).all()and abs(err.sum()-row[label+'_matched_distance_sum_px'])<1.e-7
    if len(x)+len(y):assert abs(row[label+'_f1']-2*m/(len(x)+len(y)))<1.e-12
    if ds=='dev' and j==0 and label=='raw':
     offsets0.extend(dx);reverse+=cardinality(x[:,:2],y[:,::-1]);actual+=m
   A,B=[{(u,v)for u,v in edges0 if min(t[u],t[v])>=0}for t in [ra,rb]]
   assert (len(A),len(B),len(A-B),len(B-A),len(A&B))==tuple(row[k]for k in ['raw_edges','smooth_edges','lost','gained','shared_edges'])
   assert row['usable']==int(row['smooth_f1']>=.8 and len(A)>0 and 10*len(A-B)<len(A))
   if ds!='dev'and j==0:
    for tag,q in picks[i]['top'].items():
     chosen=set(q[:10]);assert len(chosen)==min(10,picks[i]['candidates'])
     recovered=sum((rb[x]>=0 or ra[x]in chosen)and(rb[z]>=0 or ra[z]in chosen)for x,z in A-B)
     assert int(table0[i][tag])==recovered
     checked+=1
 if ds!='dev':
  data=truth[::2];cov=rows(folder/'coverage.csv')
  for tag in ('learned','geometry','agreement','strength'):
   rank=sorted(range(len(data)),key=lambda i:(-meta[i][tag],meta[i]['image_id']))
   for row in [r for r in cov if r['method']==tag]:
    n=math.ceil(len(data)*float(row['requested_coverage']));sel=[data[i]for i in rank[:n]]
    assert len(sel)==int(row['accepted_images']) and sum(r['usable']for r in sel)==int(row['usable'])
    assert sum(r['pass_f1']for r in sel)==int(row['passes'])
 ans=dict(images=len(info),independent_cardinalities=4*len(info),graphs=2*len(info),queue_checks=checked,
  archive_differences=get(folder/'scores.json')['archive_differences'])
 if offsets0:
  ans.update(raw_median_xy=np.median(offsets0,axis=0).tolist(),actual=actual,swapped=reverse)
 print(ds,ans,flush=True)
 return ans
if __name__=='__main__':
 lock=check()
 audit={ds:checkds(ds)for ds in ['dev','synthetic','experimental','wei','blur']}
 put(out/'verification.json',dict(at=now(),lock=lock,checks=audit,files={f.relative_to(out).as_posix():digest(f) for f in sorted(out.rglob('*'))if f.is_file()and f.name!='verification.json'}))
