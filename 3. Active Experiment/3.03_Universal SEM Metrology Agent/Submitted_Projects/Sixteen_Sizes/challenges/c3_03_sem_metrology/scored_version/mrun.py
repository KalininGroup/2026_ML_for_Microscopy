"""Run 3.3 solvers in the ungraded sandbox.  python mrun.py TAG seed[,seed] start[,start] task task ..."""
import fastscope,metro,sys,time,json,traceback
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]; tag=sys.argv[1]; key="semtwin_33.json" if tag.endswith("B") else "semtwin_33_teo-agent.json"
import fcntl; lock=open(OUT/('lock_'+key),'w'); fcntl.flock(lock,fcntl.LOCK_EX)          # one sandbox for each key
for task in sys.argv[4:]:
  for seed in map(int,sys.argv[2].split(",")):
    for st in map(int,sys.argv[3].split(",")):
        sp,f=metro.SOLVERS[task]; log=OUT/"runs"/tag/f"{task}_{seed}_{st}_{time.strftime('%H%M%S')}"; row=dict(task=task,seed=seed,start=st,tag=tag,log=log.name); m=None
        try:
            m=fastscope.open_sand(sp,seed,start_seed=seed*10+st,log=log,name=key); w0=time.time(); row["value"]=float(f(m)); row.update(n=len(m.trace),think=sum(x[2] for x in m.trace),real=time.time()-w0,actions=m.actions)
        except Exception as e: traceback.print_exc(); row["error"]=repr(e)
        try: m and m.close()
        except Exception as e: print("close",e)
        open(OUT/"mruns.jsonl","a").write(json.dumps(row)+"\n"); print("RESULT",json.dumps(row),flush=True)
