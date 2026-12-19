"""Runs skill sets on the simulator through the scorer's own prepare/check; only the specimen is swapped.
live.py out.jsonl task:case:first:last ... ; per seed both versions, which one goes first alternates by seed.
SETS=B (submitted skills, default), A (raster_count with stored camera axes), factory (the factory's own find_particles and raster_count);
several as SETS=A,B. Skills that a set does not have are identical to the submitted ones and are taken from skills/.
PORT = simulator port (default 7524). MLM3_DIR = folder of MLM3_Challenges.
VIEW=turned feeds the skills a camera that is turned by 90 degrees, VIEW=mirrored one that is mirrored (tests the axes measurement)."""
import os; os.environ["OMP_NUM_THREADS"]="2"
import contextlib,importlib,io,json,sys,time,traceback; from pathlib import Path
for _n in ("_duccfft","_pocketfft"):                  # limits Fourier transforms to 2 threads; skipped if this scipy has neither
    try: importlib.import_module("scipy.fft.%s.helper"%_n)._cpu_count=2
    except ImportError: pass
if os.environ.get("MLM3_DIR"): sys.path.insert(0,os.environ["MLM3_DIR"])
import numpy as np
from mlm3 import skills as S
from tem_twin3 import multiscale as ms
R=Path(__file__).resolve().parents[1]
SETS={"A":R/"earlier_versions/fixed_axes","B":R/"skills","factory":R/"earlier_versions/factory"}; which=os.environ.get("SETS","B").split(",")
au20=json.dumps({"type":"particles_on_support","seed":41,"name":"custom Au","support":{"kind":"holey","thickness_nm":20},"particles":[{"material":"Au","shape":"sphere","size_nm":{"d":20},"size_cv":0.3,"number_per_um2":25,"orientation":"random"}]})
dense=json.dumps({"type":"particles_on_support","seed":41,"name":"custom Au","support":{"kind":"continuous","thickness_nm":10},"particles":[{"material":"Au","shape":"sphere","size_nm":{"d":8},"size_cv":0.3,"number_per_um2":120,"orientation":"random"}]})
C=[1.0,1.6]
CASE={"std":(None,None),"Au":("Au_on_holey_carbon",None),"FeOx":("FeOx_core_shell",[([10,30],C)]),"powder":("MgO_Au_ZnO_powder",None),"Au20":(au20,None),"Au_dense":(dense,None),"MgO_lacey":("MgO_cubes_on_lacey",[([20,60],C),([15,45],C)])}
b0,p0=S._base,S._particles; CUR=[None]; cache={}
S._base=lambda m,s,seed,mag=None,task=None: b0(m,CUR[0] or s,seed,mag,task)
def parts(s,*r):
    if CUR[0] is None: return p0(s,*r)
    T=cache.get(CUR[0]) or cache.setdefault(CUR[0],ms.build(CUR[0])); return T.truth(*r).get("particles") or []
S._particles=parts
class Im:
    def __init__(s,i,f): s.data=f(np.asarray(i.data)); s.metadata=i.metadata
class Px:
    """passes everything on to the microscope; only camera images are turned or mirrored"""
    def __init__(s,o,f): object.__setattr__(s,"_o",o); object.__setattr__(s,"_f",f)
    def __getattr__(s,n):
        v=getattr(s._o,n)
        if n=="acquisition": return Px(v,s._f)
        if n in ("acquire_camera_image","acquire_camera_image_advanced"): return lambda *a,**k: Im(v(*a,**k),s._f)
        return v
VIEW={"turned":lambda d:np.ascontiguousarray(np.rot90(d)),"mirrored":lambda d:np.ascontiguousarray(d[:,::-1])}.get(os.environ.get("VIEW"))
cam=(lambda m:Px(m,VIEW)) if VIEW else (lambda m:m)
m=S.connect(int(os.environ.get("PORT","7524"))); mods={k:{**S.load_skills(SETS["B"]),**S.load_skills(SETS[k])} for k in which}; out=open(sys.argv[1],"a"); tally={}
for job in sys.argv[2:]:
    task,case,a,b=job.split(":")
    for seed in range(int(a),int(b)+1):
        for k in (which if seed%2 else which[::-1]):
            CUR[0],lim=CASE[case]; par,tr=S.prepare(m,task,seed)
            if task=="find_particles" and lim: sz,asp=lim[seed%len(lim)]; par={"size_nm":[float(v) for v in sz],"aspect":list(asp)}
            t=time.time(); buf=io.StringIO(); err=None
            try:
                with contextlib.redirect_stdout(buf): r=mods[k][task].run(cam(m),**json.loads(json.dumps(par)))
            except Exception: r,err={},traceback.format_exc()[-700:]
            dt=time.time()-t; ok,det=S.check(m,task,par,tr,r); tally.setdefault((task,case,k),[]).append((ok,dt))
            out.write(json.dumps(dict(task=task,case=case,set=k,seed=seed,ok=bool(ok),seconds=round(dt,1),params=par,check=det,view=os.environ.get("VIEW",""),result={a:b for a,b in (r or {}).items() if a!="positions_nm"},error=err,log=buf.getvalue()),default=float)+"\n"); out.flush()
            print("%-17s %-9s %s %d %s %5.1fs %s %s %s"%(task,case,k,seed,"ok  " if ok else "FAIL",dt,json.dumps(det,default=lambda v:round(float(v),3)),"" if task!="find_particles" else par,err or ""),flush=True)
for (t,c,k),v in tally.items(): print("== %s %s %s: %d/%d, %.1f s, score %.3f"%(t,c,k,sum(o for o,_ in v),len(v),np.mean([d for _,d in v]),np.mean([o for o,_ in v])/(1+np.mean([d for _,d in v])/300)))
