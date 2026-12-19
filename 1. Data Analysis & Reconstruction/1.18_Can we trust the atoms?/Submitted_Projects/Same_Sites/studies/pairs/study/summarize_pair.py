"""Paired resampling keeps whole parent / repeated-label groups together."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from base import *
from predict import P,Q
def loadtable(filename):
 return [dict(r,**{k:float(x)for k,x in r.items()if k not in ('dataset','detector','image','group','band','condition')}) for r in tab(out/filename)]
def subset(rr,ds,tag):return [r for r in rr if r['dataset']==ds and r['detector']==tag]
def total(rr,k):return sum(r[k]for r in rr)
def fraction(n,d):return float(n/d)if d else None
def matrix(rr,keys):
 g,ix=np.unique([r['group']for r in rr],return_inverse=True)
 vals=np.column_stack([np.bincount(ix,weights=[r.get(k,1.) for r in rr])for k in keys])
 return g,vals
def totals(rr):
 first=rr[0]
 keys=[k for k in first if type(first[k])is float]
 return dict(dataset=first['dataset'],detector=first['detector'],fields=len(rr),groups=len({r['group']for r in rr}),
   **{k:total(rr,k)for k in keys},flagged_fields=sum(r['n']>0 for r in rr),lost_fields=sum(r['lost']>0 for r in rr))
def test(rr,kind,boot=True):
 p=kind=='P'
 methods=(P+['expected']) if p else Q
 denom='n'if p else 'one'
 met='harms'if p else 'reachable'
 ceiling='p_ceiling'if p else 'q_ceiling'
 g,m=matrix(rr,[denom,met,ceiling]+methods)
 use=m[:,0]>0
 z=m.sum(0)
 rivals=methods[1:]
 ans={'budget_denominator':int(z[0]),'groups':len(g),'with_budget':int(use.sum()),
      'with_events':int((m[:,1]>0).sum()),'events':int(z[1]),'oracle_hits':int(z[2]),
      'hits':dict(zip(methods,z[3:].tolist()))}
 if p:
  expgroup=np.array([sum(r['expanding']for r in rr if r['group']==name)for name in g])
  egroup=np.array([sum(r['expanded_hits']for r in rr if r['group']==name)for name in g])
  pos=(expgroup>0)&use
  ans.update(events_in_active_groups=int(m[use,1].sum()),groups_with_harm_and_work=int((use&(m[:,1]>0)).sum()),
             expansions=int(expgroup[pos].sum()),both_signs=int(pos.sum()),sign_difference_pp=None)
  if pos.any():ans['sign_difference_pp']=float(100*np.mean(m[pos,3]/m[pos,0]-egroup[pos]/expgroup[pos]))
 if z[0]==0:return ans|dict(best=None,effect=None,lower=None,upper=None,headroom=None)
 factor=100 if p else 1
 best=rivals[int(z[4:].argmax())]
 delta=m[:,3:4]-m[:,4:]
 changes=(z[3]-z[4:])/z[0]*factor
 ans.update(best=best,effect=float(changes.min()),delta=dict(zip(rivals,changes.tolist())),
   headroom=float((z[2]-max(z[4:]))/z[0]*factor),mean_group=float((delta[use]/m[use,:1]).mean(0).min()*factor),lower=None,upper=None)
 if p:
  rates=m[use,3:]/m[use,:1]
  control=rates.mean(0)[1:]
  diff=100*(rates[:,0,None]-rates[:,1:])
  ans['pooled_effect']=ans['effect']
  ans['pooled_best']=ans['best']
  ans['best']=rivals[int(control.argmax())]
  ans['effect']=float(diff.mean(0).min())
  ans['rates_percent']=dict(zip(methods,(rates.mean(0)*100).tolist()))
  ans['delta']=dict(zip(rivals,diff.mean(0).tolist()))
  ans['headroom']=float(100*((m[use,2]/m[use,0]).mean()-control.max()))
 if boot and len(g)>1:
  w=np.random.default_rng(118).integers(0,len(g),size=(10000,len(g)))
  weight=np.zeros((10000,len(g)),np.int16)
  np.add.at(weight,(np.arange(10000)[:,None],w),1)
  den=weight@m[:,0]
  draw=weight@delta
  if p:
   den=weight[:,use].sum(1)
   draw=weight[:,use]@(diff/100)
  valid=den>0
  ans['draws']=int(valid.sum())
  if valid.any():
   vals=(draw[valid]/den[valid,None])*factor
   ans['lower'],ans['upper']=np.quantile(vals.min(1),[.025,.975]).tolist()
   ans['against_each']={v:np.quantile(vals[:,i],[.025,.975]).tolist()for i,v in enumerate(rivals)}
 return ans
def evaluate(external=False):
 key=lock()
 prefix='external-' if external else ''
 receipt=get(out/(prefix+'scored.json'))
 assert receipt['lock']==key and receipt['table']==sha(out/(prefix+'fields.csv'))
 rr=loadtable(prefix+'fields.csv')
 sens=loadtable(prefix+'sensitivity.csv')
 tables=[];results={};diagnostics=[]
 for ds in sorted({r['dataset']for r in rr}):
  results[ds]={}
  for tag in ('unet','starter'):
   r=subset(rr,ds,tag)
   tables.append(totals(r))
   checks=results[ds][tag]={}
   for k in ['P','Q']:checks[k]=test(r,k,boot=ds in ('wei','synthetic'))
   def compare(name,group):
    if not group:return
    a=test(group,'P',False);b=test(group,'Q',False)
    diagnostics.append(dict(dataset=ds,detector=tag,subset=name,fields=len(group),
     flags=a['budget_denominator'],harms=a['events'],p_hits=a['hits']['contract'],p_best=a['best'],p_effect=a['effect'],
     q_hits=b['hits']['weighted'],q_best=b['best'],q_effect=b['effect'],q_opportunities=b['events']))
   if ds in ('wei','synthetic','bfo'):
    for band in sorted({x['band'] for x in r}):
     if ds!='bfo':compare('band-'+band,[x for x in r if x['band']==band])
   if ds=='wei':
    sizes=collections.Counter(x['group'] for x in r)
    for k,g in enumerate(sorted(g for g in sizes if sizes[g]>1)):compare('remove-series-'+str(k),[x for x in r if x['group']!=g])
    compare('singletons',[x for x in r if sizes[x['group']]==1])
    compare('remove-prior-two',[x for x in r if x['image'] not in ('wei-0265','wei-0269')])
    compare('remove-busiest-two',sorted(r,key=lambda x:(-x['n'],x['image']))[2:])
   if ds=='bfo':
    for g in sorted(set(x['group']for x in r)):compare(g,[x for x in r if x['group']==g])
   s=subset(sens,ds,tag)
   for condition in sorted({x['condition']for x in s}):compare(condition,[x for x in s if x['condition']==condition])
 if not external:
  for tag in ('unet','starter'):
   for k in ['P','Q']:
    r=results['wei'][tag][k]
    p=k=='P'
    margin=10 if p else .25
    d=[x for x in diagnostics if x['dataset']=='wei' and x['detector']==tag]
    label='p_effect'if p else 'q_effect'
    good=lambda x:x is not None and x>0
    gate=dict(enough_events=r['events_in_active_groups']>=200 if p else True,groups_with_events=(r['groups_with_harm_and_work'] if p else r['with_events'])>=15,
     groups_with_budget=r['with_budget']>=15,oracle_room=r['headroom'] is not None and r['headroom']>=margin,
     enough_expansion=(r['expansions']>=100 and r['both_signs']>=10) if p else True,
     sign=good(r['sign_difference_pp'])if p else True,pooled=good(r.get('pooled_effect')) if p else True,
     margin=r['effect'] is not None and r['effect']>=margin,lower=good(r['lower']),group_direction=good(r.get('mean_group')),
     omissions=all(good(x[label])for x in d if x['subset'].startswith('remove-')),
     scales=sum(good(x[label])for x in d if x['subset'].startswith('band-'))>=2,
     transfer=good(results['synthetic'][tag][k]['effect']))
    r['criteria']=gate
    r['decision']='supported on these cohorts'if all(gate.values())else ('insufficient support or opportunity'if not all(list(gate.values())[:5])else 'benefit not demonstrated')
    r['best_dev']=results['dev'][tag][k]['best']
 table(out/(prefix+'summary.csv'),tables)
 table(out/(prefix+'stress.csv'),diagnostics)
 put(out/(prefix+'metrics.json'),results)
 print(stamp(),'metrics saved')
if __name__=='__main__':evaluate('--external'in sys.argv)
