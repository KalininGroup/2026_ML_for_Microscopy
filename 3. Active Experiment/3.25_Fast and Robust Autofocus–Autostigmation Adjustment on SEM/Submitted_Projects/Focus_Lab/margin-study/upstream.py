"""Use unmodified classical methods from the released SEM-FASTGym snapshot.
Fit each method per budget from 96 deterministic starts in each training volume.
Each trajectory for any candidate is independent of the set over which it is tuned.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from baselines.episode import run_episode,all_starts,OutOfFrames,LeftArea
from baselines.methods import METHODS
from concurrent.futures import ProcessPoolExecutor
import zlib
BUDGETS=(10,15,20,25,30,40,50)
METHODS_USED=('hill_climb','coordinate_sweep')
def table(v):
 with np.load(work/'cache'/(v+'.npz'))as f:
  h=int(f['h'])
  t={k:f[k]for k in f.files if k.startswith('measure__')}
 q=np.arange(-h,h+1)
 t.update(grid_shape=(2*h+1,)*3,margin=2,z_vals=q,x_vals=q,y_vals=q)
 return h,t
def inputs(v,t):
 st=all_starts(t)
 rng=np.random.default_rng(zlib.crc32(('select|'+v).encode()))
 return [st[i]for i in sorted(rng.choice(len(st),size=96,replace=False))]
def tune(v):
 h,t=table(v);sub=inputs(v,t);rows=[]
 for name in METHODS_USED:
  spec=METHODS[name]
  for idx,param in enumerate(spec['grid']):
   for cap in BUDGETS:
    res=[run_episode(spec['fn'],param,v,t,start,cap,None)for start in sub]
    rows.append(dict(volume=v,method=name,config=idx,budget=cap,correct=sum(r.outcome=='success'for r in res),cost=sum(r.frames for r in res),n=len(res)))
 writecsv(work/'tune'/(v+'.csv'),rows)
 return v,len(rows)
def select():
 rows=[]
 for v in vols:rows.extend(csvrows(work/'tune'/(v+'.csv')))
 out={}
 for day in days:
  for name in METHODS_USED:
   valid=[r for r in rows if dates[r['volume']]!=day and r['method']==name]
   for cap in BUDGETS:
    a=np.zeros((len(METHODS[name]['grid']),3),dtype=int)
    for r in valid:
     if int(r['budget'])==cap:a[int(r['config'])]+=[int(r['correct']),int(r['cost']),int(r['n'])]
    assert np.all(a[:,2]==96*sum(d!=day for d in dates.values()))
    k=min(range(len(a)),key=lambda i:(-a[i,0],a[i,1],i))
    out[day,name,cap]=dict(date=day,method=name,budget=cap,config=k,params=json.dumps(METHODS[name]['grid'][k]),hits=a[k,0],n=a[k,2],cost=a[k,1])
 writecsv(work/'choices.csv',list(out.values()))
 return out
if __name__=='__main__':
 assert (wd/'protocol.lock.json').exists()
 with ProcessPoolExecutor(int(os.environ.get('WORKERS','8')))as pool:
  for r in pool.map(tune,vols):print(now(),*r,flush=True)
 select()

