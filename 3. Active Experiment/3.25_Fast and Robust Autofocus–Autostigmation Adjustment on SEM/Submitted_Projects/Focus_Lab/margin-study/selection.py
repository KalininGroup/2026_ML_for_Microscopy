"""Tune image-only searches using non-test acquisition dates at each budget."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import upstream as u
from efficient import Scope,fast,call
from charged import adapter
from concurrent.futures import ProcessPoolExecutor
SCORES=('raw','half','blur','multi')
STEPS=((1,),(2,1),(3,1))
GRID=tuple((s,steps)for s in SCORES for steps in STEPS)
def scores(v):
 with np.load(work/'cache'/(v+'.npz'))as f:
  x=f['x'];m=int(f['h'])+2;av=np.logaddexp(x[...,0::4],x[...,1::4])
  vals=(np.exp(x[...,0])+np.exp(x[...,1]),av[...,1],f['blur'],av.mean(-1))
  return {s:{tuple(z-m for z in i):float(vv[i])for i in np.ndindex(*vv.shape)}for s,vv in zip(SCORES,vals)}
def hit(row):return int(row[:3]==[0,0,0] and row[5]not in ('exit','truncated'))
def partial(v):
 path=work/'pervol'/(v+'.csv')
 if path.exists():return v
 h,t=u.table(v);sub=[tuple(i-h for i in p)for p in u.inputs(v,t)]
 vals=scores(v);rows=[]
 for cap in u.BUDGETS:
  for j,(s,steps) in enumerate(GRID):
   rs=[call(Scope(q,h,cap,vals[s],None),fast,'search',steps) for q in sub]
   rows.append(dict(volume=v,method='search',config=j,budget=cap,correct=sum(map(hit,rs)),cost=sum(x[3]for x in rs),n=len(rs)))
  for name in u.METHODS_USED:
   spec=u.METHODS[name]
   for j,par in enumerate(spec['grid']):
    rs=[call(Scope(q,h,cap,None,None),adapter,t,name,par)for q in sub]
    rows.append(dict(volume=v,method=name,config=j,budget=cap,correct=sum(map(hit,rs)),cost=sum(x[3]for x in rs),n=len(rs)))
 if not (work/'tune'/(v+'.csv')).exists():u.tune(v)
 writecsv(path.with_suffix('.tmp'),rows)
 path.with_suffix('.tmp').replace(path)
 return v
def pick():
 rows=sum([csvrows(work/'pervol'/(v+'.csv'))for v in vols],[])
 out=[]
 for day in days:
  for name in ('search',*u.METHODS_USED):
   valid=[r for r in rows if dates[r['volume']]!=day and r['method']==name]
   for cap in u.BUDGETS:
    choices=GRID if name=='search'else u.METHODS[name]['grid']
    a=np.zeros((len(choices),3),dtype=int)
    for r in valid:
     if int(r['budget'])==cap:a[int(r['config'])]+=[int(r['correct']),int(r['cost']),int(r['n'])]
    assert np.all(a[:,2]==96*sum(d!=day for d in dates.values()))
    k=min(range(len(a)),key=lambda i:(-a[i,0],a[i,1],i))
    out.append(dict(date=day,method=name,budget=cap,config=k,params=json.dumps(choices[k]),hits=a[k,0],n=a[k,2],cost=a[k,1]))
 writecsv(work/'selected.csv',out)
 u.select()
def load():
 return {(r['date'],int(r['budget']),r['method'],rule):int(r['config'])for rule,path in [('camera','selected.csv'),('native','choices.csv')]for r in csvrows(work/path)}
if __name__=='__main__':
 from lock import check
 check()
 with ProcessPoolExecutor(int(os.environ.get('WORKERS','8')))as pool:
  for v in pool.map(partial,vols):print(now(),v,flush=True)
 pick()

