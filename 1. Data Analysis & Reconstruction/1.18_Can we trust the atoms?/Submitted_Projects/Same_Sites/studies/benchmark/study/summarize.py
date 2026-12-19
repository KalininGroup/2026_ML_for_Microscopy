"""Aggregate sites, spacings, ranks and paired uncertainty at the declared unit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
def fold(rr):
 n=len(rr)
 total=lambda key:sum(v[key]for v in rr)
 q=dict(n=n,groups=len({v['group_id']for v in rr}),passes=total('pass_f1'),usable=total('usable'),
    pass_no_edges=sum(v['pass_f1']and not v['raw_edges']for v in rr),no_edges=sum(not v['raw_edges']for v in rr),
    pass_with_loss=sum(v['pass_f1'] and v['lost']>0 for v in rr),
    pass_severe=sum(v['pass_f1'] and v['severe']==1 for v in rr),raw_passes=sum(v['raw_f1']>=.8 for v in rr))
 for j in ('refs','both','raw_only','smooth_only','neither','edges','shared_edges','raw_edges','smooth_edges','lost','gained'):q[j]=total(j)
 q['pooled_loss']=ratio(total('lost'),total('raw_edges'))
 q['mean_loss']=ratio(sum(v['loss'] for v in rr if v['loss']is not None),n-q['no_edges'])
 for name in ('raw','smooth'):
  fields=['tp','fp','fn','matched_distance_sum_px']
  z=metrics.pooled([{field:r[name+'_'+field]for field in fields}for r in rr]);z.pop('n_images')
  z['macro_f1']=total(name+'_f1')/n;z['no_match']=sum(r[name+'_tp']==0 for r in rr)
  for col,den in [('site_sum','both'),('edge_sum','shared_edges'),('signed_sum','shared_edges')]:
   z[col[:-3]+'px']=ratio(total(name+'_'+col),total(den))
   z[col[:-3]+'pm']=ratio(sum(v[name+'_'+col]*float(v['nm'])*1000 for v in rr),total(den))if all(v['nm']for v in rr)else None
  q.update({name+'_'+field:v for field,v in z.items()})
 return q
def strata(rr,field):
 for label in sorted({v[field]for v in rr}):
  group=[v for v in rr if v[field]==label]
  yield dict(stratum=field,value=label,**fold(group))
def order(rr,tag):return np.array(sorted(range(len(rr)),key=lambda i:(-rr[i][tag],rr[i]['image_id'])))
def curve(rr,tag,which='smooth'):
 n=len(rr);ix=order(rr,tag)
 source=[dict(image_id=r['image_id'],image_confidence=r[tag],**{f:r[which+'_'+f]for f in ('tp','fp','fn','f1','matched_distance_sum_px')}) for r in rr]
 ans=[]
 for stat in metrics.selective_curve(source):
  k=stat['accepted_images'];sel=[rr[i]for i in ix[:k]];z=fold(sel)
  passed=z['passes' if which=='smooth' else 'raw_passes']
  assert abs(passed/n-stat['reliable_yield'])<1.e-12
  ans.append(dict(method=tag,readout=which,passes=passed,usable=z['usable']if which=='smooth'else None,
     useful_yield=z['usable']/n if which=='smooth'else None,pass_severe=z['pass_severe']if which=='smooth'else None,**stat))
 return ans
def resample(rr):
 labels,gid=np.unique([r['group_id'] for r in rr],return_inverse=True)
 g=len(labels)
 draw=np.random.default_rng(118).integers(0,g,size=(10000,g))
 w=np.zeros((10000,g),np.int16)
 np.add.at(w,(np.arange(10000)[:,None],draw),1)
 return w,gid,labels
def pct(x):
 return [float(f)for f in np.percentile(x,[2.5,97.5])]
def ties(rr,s,k,field='usable'):
 cut=rr[order(rr,s)[k-1]][s]
 prev=[v for v in rr if v[s]>cut];eq=[v for v in rr if v[s]==cut]
 free=k-len(prev);t=sum(v[field]for v in eq);g=sum(v[field]for v in prev)
 return dict(tie_count=len(eq),tie_slots=free,minimum=g+max(0,free-len(eq)+t),maximum=g+min(t,free),expected=g+t*free/len(eq))
def paired(rr,tags):
 n=len(rr);keep=math.ceil(.75*n);u=np.array([v['usable']for v in rr]);f=np.array([v['pass_f1']for v in rr])
 ranks={tag:order(rr,tag)for tag in tags}
 mask={tag:(np.argsort(idx)<keep).astype(int)for tag,idx in ranks.items()}
 w,gid,labels=resample(rr)
 dist={tag:[]for tag in tags}
 for j in range(0,len(w),200):
  batch=w[j:j+200,gid].astype(np.int32);den=batch.sum(1)
  K=(3*den+3)//4
  for tag,ix in ranks.items():
   V=batch[:,ix]
   take=np.clip(K[:,None]+V-np.cumsum(V,axis=1,dtype=np.int32),0,V)
   assert (take.sum(1)==K).all()
   dist[tag].append((take@u[ix])/den)
 dist={tag:np.concatenate(seq)for tag,seq in dist.items()}
 control=[];margin=ties(rr,'learned',keep)
 for tag in tags:
  d=mask['learned']-mask[tag];lo,hi=pct(100*(dist['learned']-dist[tag]))
  bound=ties(rr,tag,keep)
  count=int(mask[tag]@u)
  control.append(dict(method=tag,slots=keep,usable=count,passes=int(mask[tag]@f),headroom=min(keep,int(u.sum()))-count,
    delta=int(d@u),pp=100*int(d@u)/n,lower_pp=lo,upper_pp=hi,exchanged=int((d>0).sum()),
    favorable=int((d>0)@u),unfavorable=int((d<0)@u),
    worst_delta=margin['minimum']-bound['maximum'],best_delta=margin['maximum']-bound['minimum'],**bound))
 return control
def drop(rr,tags):
 by=Counter(r['group_id']for r in rr)
 q=[]
 variants=[{g}for g in by]+[{g for g,v in by.items()if v>1}]
 for omit in variants:
  z=[r for r in rr if r['group_id']not in omit]
  if not z:continue
  k=math.ceil(.75*len(z))
  got={t:sum(z[i]['usable']for i in order(z,t)[:k])for t in tags}
  q.append(dict(omit=','.join(sorted(omit)),remaining=len(z),slots=k,**got))
 return q
def measure_error(rr):
 valid=[r for r in rr if r['loss']is not None]
 if not valid:return []
 def test_scores(ss):
  ref=np.array([v['loss']for v in ss]);q=[]
  for tag in ('risk','geometry','agreement','relative'):
   p=np.array([v[tag] for v in ss])
   if tag=='agreement':p=1-p
   elif tag!='risk':p=-p
   q.append(dict(method=tag,n=len(ss),predicted=float(p.mean()),actual=float(ref.mean()),
     mae=float(np.abs(p-ref).mean()),rmse=float(np.sqrt(((p-ref)**2).mean()))))
  return q
 return test_scores(valid)
def study(ds):
 folder=out/ds
 summary=[];curves=[];rr=[];strat=[]
 z=get(folder/'measurements.json')
 if ds!='dev':
  confidence=get(folder/'ranking.json')
  tags=[t for t in confidence[0]if t not in ('image_id','risk','starter_raw','raw_strength')]
 for tag in ('starter','unet'):
  a=[v for v in z if v['detector']==tag]
  summary.append(dict(detector=tag,**fold(a)))
  if ds in ('dev','synthetic','wei'):
   for c in strata(a,'material'if ds=='wei'else'noise'):strat.append(dict(detector=tag,**c))
  if ds=='dev':continue
  assert [r['image_id']for r in a]==[r['image_id']for r in confidence]
  data=[{**r,**conf}for r,conf in zip(a,confidence)]
  for method in ([s for s in tags if s!='starter'] if tag=='unet'else ['starter']):
   curves.extend([dict(detector=tag,**u)for u in curve(data,method)])
  if tag=='unet':curves.extend([dict(detector='unet',**u)for u in curve(data,'starter')])
  curves.extend([dict(detector=tag,**u)for u in curve(data,'starter_raw'if tag=='starter'else 'raw_strength','raw')])
  if tag=='unet':rr=data
 table(folder/'summary.csv',summary)
 if strat:table(folder/'strata.csv',strat)
 if ds=='dev':return
 table(folder/'coverage.csv',curves)
 table(folder/'per-frame.csv',rr)
 loss_scores=measure_error(rr)
 if loss_scores:table(folder/'calibration.csv',loss_scores)
 if ds in ('synthetic','wei'):
  q=paired(rr,tags);table(folder/'paired.csv',q)
  N=len(rr);k=math.ceil(.75*N)
  orders={tag:np.argsort(order(rr,tag))+1 for tag in tags}
  table(folder/'decisions.csv',[dict(image_id=r['image_id'],usable=r['usable'],passes=r['pass_f1'],**{s:int(ix[i]) for s,ix in orders.items()})for i,r in enumerate(rr)])
  if ds=='wei':
   omissions=drop(rr,tags);table(folder/'omissions.csv',omissions)
   verdict={}
   support=get(out/'trained.json')['support']
   event_groups=len({v['group_id']for v in rr if v['pass_f1']and v['severe']==1})
   def scale(q):return 'low' if float(q['nm'])*1000<8 else 'high' if float(q['nm'])*1000>15 else 'middle'
   def cap(z,key):return sum(z[i]['usable']for i in order(z,key)[:math.ceil(.75*len(z))])
   for t in tags:
    if t=='learned':continue
    comp=next(v for v in q if v['method']==t)
    omit=[r['learned']-r[t] for r in omissions[:-1] if r['remaining']<N-1]
    good=comp['worst_delta']>=3 and comp['lower_pp']>0 and min(omit)>0
    bad=comp['best_delta']<=-3 and comp['upper_pp']<0 and max(omit)<0
    scale0={}
    for band in ['low','middle','high']:
     selected=[v for v in rr if scale(v)==band]
     if selected:scale0[band]=cap(selected,'learned')-cap(selected,t)
    good=good and sum(d>0 for d in scale0.values())>=2
    bad=bad and sum(d<0 for d in scale0.values())>=2
    verdict[t]=dict(decision='insufficient support' if event_groups<5 or not support['eligible'] else 'learned' if good else 'control' if bad else 'inconclusive',
      bands=scale0,events=event_groups,min_omit=min(omit),max_omit=max(omit),**comp)
   put(folder/'verdict.json',verdict)
 if ds in ('experimental','wei','blur'):
  tol=rows(folder/'sensitivity.csv')
  cuts=[]
  for tol0 in ('1.0','3.0'):
   for tag in ['starter','unet']:
    data=[r for r in tol if r['radius']==tol0 and r['detector']==tag]
    assert len(data)==len(rr)
    res={key:sum(int(r[key])for r in data)for key in ('pass_f1','usable','raw_edges','lost','gained','shared_edges','raw_only','smooth_only')}
    cuts.append(dict(tolerance=tol0,detector=tag,**res))
  table(folder/'tolerance.csv',cuts)
 print(ds,'done',flush=True)
if __name__=='__main__':
 check()
 for ds in ('dev','synthetic','experimental','wei','blur'):study(ds)
