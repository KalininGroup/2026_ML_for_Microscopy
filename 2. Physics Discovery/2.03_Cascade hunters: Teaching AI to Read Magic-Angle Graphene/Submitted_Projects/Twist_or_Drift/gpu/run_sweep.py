"""One upstream tbg-ipt sweep with the optional scalar-Hartree lattice backend."""
from pathlib import Path
import sys,os,runpy,argparse,time,datetime
p=argparse.ArgumentParser()
p.add_argument('--solver',type=Path,required=True)
p.add_argument('--device',type=int,required=True)
p.add_argument('--params',type=Path,required=True)
p.add_argument('--directory',type=Path,required=True)
p.add_argument('--stop',type=float,default=4.)
p.add_argument('--temperature',type=float,default=11.6)
p.add_argument('--step',type=float,default=.1)
p.add_argument('--start',type=float,default=0.)
p.add_argument('--seed',type=Path)
p.add_argument('--sample-len',type=int,default=6)
a=p.parse_args()
os.environ.update(IPT_TERMS='lmf',IPT_PARAMS=str(a.params.resolve()),IPT_NPROC='1')
for key in ('IPT_U','IPT_U2','IPT_T0'):os.environ.pop(key,None)
sys.path.insert(0,str(a.solver.resolve()/'src'))
import cupy as cp
cp.cuda.Device(a.device).use()
cp.get_default_memory_pool().set_limit(size=768*2**20)
import lmf_gpu
lmf_gpu.enable()
cmd=[str(a.solver.resolve()/'src'/'sweep.py'),'--start',str(a.start),'--stop',str(a.stop),'--step',str(a.step),
     '--T',str(a.temperature),'--sample_len',str(a.sample_len),'--maxit','200','--dir',str(a.directory.resolve())]
if a.seed:cmd+=['--seed',str(a.seed.resolve())]
print('UTC',datetime.datetime.now(datetime.timezone.utc).isoformat(),'GPU',a.device,flush=True)
t=time.perf_counter()
sys.argv=cmd
runpy.run_path(cmd[0],run_name='__main__')
print('elapsed',time.perf_counter()-t,'device_pool_mib',cp.get_default_memory_pool().total_bytes()/2**20,flush=True)
