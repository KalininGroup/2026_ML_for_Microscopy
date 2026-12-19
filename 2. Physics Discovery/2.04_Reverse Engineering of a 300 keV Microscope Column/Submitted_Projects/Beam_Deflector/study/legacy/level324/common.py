"""Public design and I/O. Fit methods consume only the ordered camera records."""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/"l2"))
def read(p):return json.loads(Path(p).read_text())
def data(p):
    rows=[json.loads(s) for s in Path(p).read_text().splitlines()]
    if any(set(r)-{"control","meta","pixels","intensity","x","y","r","det"} for r in rows):
        raise ValueError("unexpected camera fields")
    return rows
def save(p,x):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open("x") as out:print(json.dumps(x,allow_nan=False,indent=1),file=out)
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def seal(name,files):
    with Path(name).open("x") as f:
        for p in files:print(digest(p),"",p,file=f)
def verify(p):
    for row in Path(p).read_text().splitlines():
        h,name=row.split("  ",1)
        if digest(name)!=h:raise ValueError(name)
NOM=read(BASE/"public_nominal.json")
PUBLIC=read(BASE/"public_parameters.json")
def scale(e,k):
    return {"z_mm":2.,"gain":.05,"half_width_mm":.15*NOM[e].get("half_width_mm",1.),
            "rotation_deg":5.,"gain_mT_per_unit":.1*NOM[e].get("gain_mT_per_unit",.1),
            "hysteresis":.002}[k]
def prior():
    return {e:{k:[NOM[e].get(k,0.),scale(e,k)] for k in keys} for e,keys in PUBLIC.items()}
def label(r):return "well" if r<.1 else "coarse" if r<.5 else "not"
def official(estimates,count,seed):
    if seed<0 or count>3000:raise ValueError("invalid identifier or image count")
    assert {e:sorted(row) for e,row in estimates.items()}==PUBLIC
    verdict={}
    for e,row in estimates.items():
        for k,(x,u) in row.items():
            if not (math.isfinite(x) and math.isfinite(u) and u>0):raise ValueError((e,k,x,u))
            verdict[e+"."+k]=label(u/scale(e,k))
    if len(verdict)!=52:raise ValueError(len(verdict))
    return dict(team="ASTRA",level="L3",seed=seed,acquisitions=count,estimates=estimates,identifiability=verdict)
def convert38(frames):
    if len(frames)!=38:raise ValueError(len(frames))
    rows=[];det=[None]*4
    for j,r in enumerate(frames):
        q=r["control"]
        if q["j"]!=j or q["sign"]!=1:raise ValueError(f"incorrect sequence at {j}")
        if q["br"]:det.append(r.get("det"));continue
        rows.append([q[k] for k in ("i","b","d","a","c2")]+[r[k] for k in ("x","y","r")]+[r["intensity"]/r["meta"]["electrons"]])
    return dict(nom=NOM,obs=rows,det=det)
def fill(part):
    full=prior()
    for e,row in part.items():full[e].update(row)
    return full
