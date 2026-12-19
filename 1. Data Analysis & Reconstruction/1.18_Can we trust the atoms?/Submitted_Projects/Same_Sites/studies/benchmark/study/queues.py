"""Coverage under perfect label verification is a bound on opportunities, not a physical recovery."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
from inspect_sites import recovered,loadq
from infer import load_block,block_at
def feasible(ra,rb,e,idx,k=10):
 # Each previously measured edge needs restoration of one or two particular raw endpoints.
 pool=set(idx.tolist());needs=Counter()
 for i,j in e:
  if ra[i]<0 or ra[j]<0:continue
  key=tuple(sorted(int(ra[v])for v in [i,j] if rb[v]<0))
  if key and all(x in pool for x in key):needs[key]+=1
 chosen=set()
 for _ in range(k):
  remaining=Counter()
  for key,count in needs.items():
   left=tuple(v for v in key if v not in chosen)
   if left and len(left)<=k-len(chosen):remaining[left]+=count
  if not remaining:break
  def gain(left):
   total=remaining[left]+(sum(remaining.get((j,),0)for j in left)if len(left)>1 else 0)
   return (-total/len(left),-total,left)
  chosen.update(min(remaining,key=gain))
 return sum(v for key,v in needs.items()if all(i in chosen for i in key))
def evalq(ds):
 folder=out/ds
 assert digest(folder/'selected.json')==get(folder/'seal.json')['selected']
 rr=records(ds);chosen=get(folder/'selected.json')
 f=[v for v in get(folder/'measurements.json')if v['detector']=='unet']
 with np.load(folder/'assignments.npz',allow_pickle=False)as data:ids,offsets=data['pairs'],data['offsets']
 block=load_block(ds,'unet');X,cut=loadq(ds);detail=[];table0=[]
 for i,(r,t,v)in enumerate(zip(rr,chosen,f,strict=True)):
  assert r['image_id']==t['image_id']==v['image_id']
  y=case(r,'xy');e=edges(y)
  a,b=block_at(block,i);a=a[:,:2];b=b[:,:2]
  ra,rb=ids[offsets[2*i]:offsets[2*i+1]].T
  idx=X[cut[i]:cut[i+1],0].astype(int)
  assert len(idx)==t['candidates']
  bound=feasible(ra,rb,e,idx)
  raw=(ra[e]>=0).all(1);prev=(rb[e]>=0).all(1)
  row=dict(image_id=r['image_id'],group_id=r['group_id'],noise=r['noise'],nm=r['nm'],lost=v['lost'],pool=len(idx),greedy=bound,reachable=recovered(idx,ra,rb,e)[0])
  for tag,order in t['top'].items():
   assert len(set(order))==len(order)==min(20,len(idx))and set(order)<=set(idx)
   for size in (5,10,20):
    pick=np.array(order[:size],int)
    potential,hits=recovered(pick,ra,rb,e)
    if size==10:
     row[tag]=potential
     assert potential<=v['lost']
    net=gain=damage=added=None
    if size==10:
     # Compare the entire new Gaussian list under the original scorer.
     aug=align(np.vstack([b,a[pick]]),y)[0] if len(pick)else rb
     after=(aug[e]>=0).all(1)
     gain=int((raw&~prev&after).sum())
     damage=int((prev&~after).sum());added=int((~prev&after).sum())
     net=added-damage
    detail.append(dict(image_id=r['image_id'],method=tag,budget=size,slots_used=len(pick),sites=hits,
        potential=potential,rematched_lost_now_present=gain,rematched_preexisting_now_missing=damage,
        rematched_all_new=added,net_edges=net))
  table0.append(row)
 table(folder/'queue.csv',table0);table(folder/'queue-detail.csv',detail)
 stats=[]
 for size in (5,10,20):
  for tag in t['top']:
   q=[r for r in detail if r['method']==tag and r['budget']==size]
   assert len(q)==len(rr)
   sums={key:sum(r[key]for r in q)if q[0][key]is not None else None for key in list(q[0])[3:]}
   stats.append(dict(method=tag,budget=size,n=len(q),**sums))
 table(folder/'queue-summary.csv',stats)
 summary=contrast(ds,table0)
 put(folder/'queue-verdict.json',summary)
 print('queue',ds,summary.get('decision'),summary.get('delta'),flush=True)
def contrast(ds,rows0):
 train=get(out/'queue-fit.json')
 if not train['eligible']:return dict(decision='too few development events',**train)
 group=defaultdict(list);stratum=defaultdict(list)
 method=train['baseline']
 for r in rows0:
  group[r['group_id']].append(r)
  if r['nm']:
   pm=float(r['nm'])*1000;band='below8'if pm<8 else 'above15' if pm>15 else '8to15'
   stratum[band].append(r)
 def avg(v,key):return float(np.mean([row[key]for row in v]))
 def diff(v):
  by=defaultdict(list)
  for r in v:by[r['group_id']].append(r['learned']-r[method])
  return float(np.mean([np.mean(z)for z in by.values()]))
 means={tag:float(np.mean([avg(group[g],tag)for g in sorted(group)]))for tag in list(rows0[0])[8:]}
 delta=diff(rows0)
 out0=dict(rival=method,delta=delta,means=means,lost=sum(z['lost']for z in rows0),reachable=sum(z['reachable']for z in rows0),candidate_fields=sum(z['pool']>10 for z in rows0),
    loss_groups=sum(max(y['reachable']for y in z)>0 for z in group.values()),decision='descriptive',frame_delta=avg(rows0,'learned')-avg(rows0,method))
 if ds in ('wei','synthetic'):
  d=np.asarray([avg(group[g],'learned')-avg(group[g],method)for g in sorted(group)])
  rng=np.random.default_rng(118)
  low,high=np.percentile(d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1),[2.5,97.5])
  out0.update(lower=float(low),upper=float(high))
 if ds=='wei':
  by_band={k:diff(v)for k,v in stratum.items()}
  removed={g:diff([v for v in rows0 if v['group_id']!=g])for g,z in group.items() if len(z)>1}
  headroom=float(np.mean([avg(z,'greedy')-avg(z,method)for z in group.values()]))
  rev=float(np.mean([avg(z,'greedy')-avg(z,'learned')for z in group.values()]))
  out0.update(bands=by_band,omission=removed,attainable_gap=headroom,reverse_gap=rev)
  adequate=out0['reachable']>=100 and out0['loss_groups']>=15
  success=delta>=.5 and low>0 and min(removed.values())>0 and sum(x>0 for x in by_band.values())>=2
  fail=delta<=-.5 and high<0 and max(removed.values())<0 and sum(x<0 for x in by_band.values())>=2
  out0['decision']='insufficient opportunities'if not adequate or (rev if delta<0 else headroom)<1 else 'learned' if success else 'control' if fail else 'inconclusive'
 return out0
if __name__=='__main__':
 check()
 for ds in ('synthetic','experimental','wei','blur'):evalq(ds)
