"""Post-analysis replication of the prespecified metadata diagnostic on the native simulator.
Boundary status is the only signal the policy consumes. Simulator rendering is memoized
by setpoint within a volume, and charged explicitly on every move as usual.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from native_check import flag,SEMSimulator,start_list
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
def run(v):
 with np.load(work/'episodes'/(v+'.npz'))as f:
  starts=f['starts'].tolist();arm=f['arms'].tolist().index('metadata')
  y=f['results'][:,arm];codes=f['reasons'].tolist();caps=f['budgets'].tolist()
 with np.load(work/'cache'/(v+'.npz')) as f:keys=f['hashes'];h=int(f['h'])
 assert list(map(tuple,starts))==start_list(h)
 sim=SEMSimulator(data,volume_id=v,max_steps=25,open_world_margin=2)
 raw=sim._render_at
 @lru_cache(maxsize=2560)
 def cached(offset):
  pic=raw(offset)
  assert hashlib.sha256(pic.tobytes()).hexdigest()==keys[tuple(k+h+2 for k in offset)].decode()
  return pic
 sim._render_at=cached
 verified=[];n=0;t=0
 for i,q in enumerate(starts):
  try:r=flag(sim,v,q)
  except StopIteration:r=sim.stop()
  row=y[caps.index(25),i]
  assert [*r.final_offset,r.steps]==list(row[:4])
  assert r.outcome==('truncated' if codes[row[5]]=='truncated' else 'success'if list(row[:3])==[0,0,0]else 'wrong_stop')
  n+=int(r.success);t+=int(r.outcome=='truncated');verified.append(r.steps)
 info=cached.cache_info()
 cached.cache_clear()
 res=dict(volume=v,starts=len(starts),exact=n,truncated=t,mean_steps=float(np.mean(verified)),unique_renders=info.misses,cache_hits=info.hits)
 print(now(),v,len(starts),flush=True)
 return res
if __name__=='__main__':
 from lock import check
 check()
 with ProcessPoolExecutor(5)as pool:res=list(pool.map(run,vols))
 assert sum(r['starts']for r in res)==25346
 writecsv(work/'native_interface.csv',res)
 print('Native validation complete',sum(r['exact']for r in res))
