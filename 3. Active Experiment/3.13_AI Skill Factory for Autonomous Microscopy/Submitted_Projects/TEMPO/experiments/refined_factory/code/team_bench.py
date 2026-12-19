"""PARALLAX acquisition counts around the unmodified official grader."""
from mlm3 import skills as s
import sys,os,json,argparse
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('folder',type=Path)
p.add_argument('--port',type=int,required=True)
p.add_argument('--seeds',type=int,default=3)
p.add_argument('--first-seed',type=int,default=1)
p.add_argument('--tasks',nargs='+',choices=s.TASKS)
a=p.parse_args()
if not 1<=a.first_seed<=a.first_seed+a.seeds-1<=60: p.error('Team development seeds are 1 through 60')
original=s.prepare
counts={}
def prepare(m,task,seed):
    cls=type(m.acquisition)
    method=cls.acquire_camera_image
    base=getattr(method,'original',method)
    cls.acquire_camera_image=base
    result=original(m,task,seed)
    counts.setdefault(task,[]).append(0)
    def counted(self,*args,**kwargs):
        counts[task][-1]+=1
        return base(self,*args,**kwargs)
    counted.original=base
    cls.acquire_camera_image=counted
    return result
s.prepare=prepare
r=s.evaluate(str(a.folder),seeds=range(a.first_seed,a.first_seed+a.seeds),port=a.port,tasks=a.tasks)
r['acquisitions']=counts
(a.folder/'result.json').write_text(json.dumps(r,indent=2,default=float))
print('Official score',r['score'])
