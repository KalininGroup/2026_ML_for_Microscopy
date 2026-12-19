"""Paired all-start study. Archived result format described in the README."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from selection import load,GRID,SCORES
from efficient import Scope,call,flag_probe,policy,fast,COLS,describe
import upstream as u
from charged import adapter,native
from learn import train,partitions
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import gzip
ARMS=['search','hybrid','swap','swap4','random','probe','legacy','legacyH','old4','old4H','stay','blind','metadata','two','axis','axisH','hill_cam','sweep_cam','hill_up','sweep_up']+[s+k for s in SCORES for k in ('','H')]
def start_list(h):return list(product(range(-h,h+1),repeat=3))
def donor(start,h,jumps):
 a=jumps[start];q=tuple(i+j for i,j in zip(start,a))
 if q not in jumps:return (a,(0,0,0)),1
 return (a,jumps[q]),0
def conditions(v,budget,sel):
 d=dates[v]
 s,steps=GRID[sel[d,budget,'search','camera']]
 return s,steps,[(k,rule,name,u.METHODS[name]['grid'][sel[d,budget,name,rule]]) for rule,suffix in [('camera','cam'),('native','up')]for prefix,name in zip(('hill','sweep'),u.METHODS_USED)for k in (prefix+'_'+suffix,)]
def run_one(v,reg,sel):
 h,t=u.table(v);starts=start_list(h)
 with np.load(work/'cache'/(v+'.npz'))as q:sc,jumps=describe(q,reg)
 rng=np.random.default_rng(3251616+int(v[-2:]))
 shift=int(rng.integers(1,len(starts)))
 controls=[donor(starts[(i+shift)%len(starts)],h,jumps)for i in range(len(starts))]
 noise=rng.integers(-3,4,size=(len(starts),2,3)).tolist()
 cube=np.zeros((len(u.BUDGETS),len(ARMS),len(starts),len(COLS)),dtype=np.int16)
 reasons=['fixed','guard','exit','truncated','static','metadata','midpoint','jump','explicit']
 for bi,budget in enumerate(u.BUDGETS):
  s,steps,official=conditions(v,budget,sel)
  for i,q in enumerate(starts):
   def E(k=s,rule='camera'):return Scope(q,h,budget,sc[k],jumps,rule=rule)
   ctrl=controls[i][0]
   rows=[call(E(),fast,'search',steps),call(E(),fast,'learn',steps),call(E(),fast,'swap',steps,ctrl),call(E('multi'),fast,'swap',(1,),ctrl),call(E(),fast,'random',steps,noise[i]),call(E(),fast,'probe',steps,[(0,0,0)]*2)]
   for score in ['raw','multi']:
    for mode in ['search','learn']:rows.append(call(E(score),policy,mode))
   rows.extend([call(E(),policy,'stay'),call(E(),policy,'corners'),call(E(),flag_probe),call(E(),policy,'jump'),call(E(s,'axes'),fast,'search',steps),call(E(s,'axes'),fast,'learn',steps)])
   for nm,rule,name,par in official:
    assert ARMS[len(rows)]==nm
    rows.append(call(E(),adapter,t,name,par) if rule=='camera' else native(t,v,h,q,budget,name,par))
   for score in SCORES:
    for mode in ('search','learn'):rows.append(call(E(score),fast,mode))
   for arm,r in zip(ARMS,rows,strict=True):
    assert r[3]<=budget
    if arm not in ('metadata','hill_cam','sweep_cam','hill_up','sweep_up'):assert r[5]!='truncated'
    r[5]=reasons.index(r[5])
   cube[bi,:,i,:]=rows
 dest=work/'episodes'/(v+'.npz');dest.parent.mkdir(exist_ok=True,parents=True)
 with dest.with_suffix('.tmp').open('wb')as f:
  np.savez_compressed(f,results=cube,starts=starts,columns=COLS,arms=ARMS,reasons=reasons,budgets=u.BUDGETS,shift=shift,incomplete=sum(n for x,n in controls),date=dates[v])
 dest.with_suffix('.tmp').replace(dest)
 return v,len(starts),sha(dest)
def run_date(d):
 a,b=partitions()['day'+d]
 assert b==[v for v in vols if dates[v]==d]and all(dates[v]!=d for v in a)
 reg=train(a)
 sel=load()
 for v in b:
  p=work/'episodes'/(v+'.npz')
  if not p.exists():print(now(),*run_one(v,reg,sel),flush=True)
 return d
if __name__=='__main__':
 from lock import check
 check()
 with ProcessPoolExecutor(7)as pool:list(pool.map(run_date,days))

