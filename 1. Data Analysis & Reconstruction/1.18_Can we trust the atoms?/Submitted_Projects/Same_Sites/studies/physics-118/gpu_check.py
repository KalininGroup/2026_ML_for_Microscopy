"""GPU against CPU: static null and one static displaced scene, then a timed thermal block. Usage: GPU118=<dir> python -I -B gpu_check.py"""
import sys,time,json
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here))
import numpy as np,render118 as r,abtem
assert r.DEV=='gpu'
import cupy;print('cupy',cupy.__version__,cupy.cuda.runtime.getDeviceCount(),'device',flush=True)
out={}
for n in('null','Ti+10'):
    t=time.monotonic();g=r.run(r.cell(*r.SCENES[n]));dt=time.monotonic()-t
    c=np.load(here/'static'/(n+'.npz'))['planes']
    out[n]=dict(seconds=round(dt,1),max_abs_diff=float(np.abs(g-c).max()),max_rel_diff=float((np.abs(g-c)/c.max()).max()))
    print(n,out[n],flush=True)
amp=json.loads((here/'amplitudes.primary.json').read_text());at=r.cell(0,0,0)
t=time.monotonic();a=r.run(abtem.FrozenPhonons(at,num_configs=4,sigmas=r.sigmas(amp,at),seed=118001));dt=time.monotonic()-t
b=r.run(abtem.FrozenPhonons(at,num_configs=4,sigmas=r.sigmas(amp,at),seed=118001))
out['thermal_null_4cfg']=dict(seconds=round(dt,1),repeat_max_abs_diff=float(np.abs(a-b).max()),mean_by_plane=[float(x.mean()) for x in a])
print(out['thermal_null_4cfg'],flush=True)
(here/'gpu_check.json').write_text(json.dumps(out,indent=1))
