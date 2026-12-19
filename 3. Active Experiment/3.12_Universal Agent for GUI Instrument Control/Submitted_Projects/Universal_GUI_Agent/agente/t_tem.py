"""Practica: t_tem.py <gui> <layout:semilla> tareas...  (comprueba con las API, como el test)."""
import os, sys, time, traceback
import numpy as np
from mlm3 import gui_agent as ga
import banco
import my_agent as A
gui=sys.argv[1]; lay,seed=sys.argv[2].split(":"); tasks=sys.argv[3:] or ga.TASKS[1:]
b=ga.Bench(gui, ga.PLACEMENTS[int(seed)%3], True, lay, int(seed), int(os.environ.get("LEVEL","1"))); c=ga.Checker(b); info={"instrument":b.kind,"level":int(os.environ.get("LEVEL","1"))}
rng=np.random.default_rng(int(seed))
for t in tasks:
    ga.prepare(c); st=c.setup(t); arg=None; res=None; t0=time.time()
    try:
        if t=="change_magnification": arg=float(rng.choice([0.5,2,5])); res=A.change_magnification(b.screen,info,arg)
        elif t=="change_beam_diameter": arg=float(rng.choice([0.5,2.0])); res=A.change_beam_diameter(b.screen,info,arg)
        elif t=="store_image": res=A.store_image(b.screen,info,"runs/t_tem")
        elif t=="run_api_sequence":
            calls,exp=c.sequence(rng); st["sequence"]=exp; b.screen.wait(1.5); arg=calls; res=A.run_api_sequence(b.screen,info,calls)
        else: res=getattr(A,t)(b.screen,info)
    except Exception: traceback.print_exc(limit=-3)
    b.screen.wait(1); print(lay,seed,t,arg,"->",res,c.check(t,st,arg,res),"%.0fs"%(time.time()-t0),flush=True)
b.close()
