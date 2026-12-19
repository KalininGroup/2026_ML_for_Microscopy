"""Recalculate all signed responses and coverage from paired observations. Stdlib only."""
import os, csv, gzip, hashlib, json
from pathlib import Path
from statistics import median, fmean
from collections import defaultdict
from math import isfinite
wd=Path(__file__).resolve().parent
p=Path(os.environ.get("STEM_SIM", wd/"results"))
def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()
for lock in ["protocol","amendment"]:
    manifest=json.loads((wd/(lock+".lock.json")).read_bytes())
    for name,value in manifest["files"].items():
        if lock=="protocol" and name=="read.py":name="pre-amendment-read.py"
        assert digest(wd/name)==value,name
def save(name,rows):
    with (p/(name+".csv")).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def aggregate(seq,agg=fmean):
    v=[x for x in seq if x is not None and isfinite(x)]
    return agg(v) if v else None
def lookup(r):return tuple(r[i] for i in ("scene","pixel","pm","axis","phase","cell"))
with (open(p/"shifts.csv",newline="") if (p/"shifts.csv").exists() else gzip.open(p/"shifts.csv.gz","rt",newline="")) as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(set(lookup(r)+(r['peak'],r['method']) for r in rows))==41472
refs={lookup(r):float(r["raw"]) for r in rows if r["peak"]=="0" and r["method"]=="fit"}
groups=defaultdict(list)
dims="scene pixel peak pm method axis phase".split()
for r in rows:groups[tuple(r[k] for k in dims)].append(r)
phase=[]; combined=defaultdict(list)
values="raw smooth change raw_abs_cross smooth_abs_cross fit_ref raw_less_ref smooth_less_ref scaled_raw scaled_smooth scaled_change scaled_error_change".split()
for key,group in groups.items():
    paired=[]; success=[0,0];count=[0,0];eligible=0
    assert len(group)==16
    control=key[0] in ("analytic","column")
    for r in group:
        a,b,c,d=map(float,(r["raw"],r["smooth"],r["raw_cross"],r["smooth_cross"]))
        for i,(v,x) in enumerate(((a,c),(b,d))):
            count[i]+=int(isfinite(v) and isfinite(x))
            success[i]+=int(.9<=v<=1.1 and abs(x)<=.1)
        if not all(map(isfinite,(a,b,c,d))):continue
        ref=refs[lookup(r)]
        target=1 if control else ref
        good=isfinite(target) and target>.2
        eligible+=int(good)
        scaled=(a/target,b/target,(b-a)/target,abs(b/target-1)-abs(a/target-1)) if good else (None,)*4
        paired.append((a,b,b-a,abs(c),abs(d),ref,a-ref,b-ref,*scaled))
    obj=dict(zip(dims,key),n=16,raw_n=count[0],smooth_n=count[1],paired=len(paired),scaled_n=eligible,
             pass_raw=success[0] if control else None,pass_smooth=success[1] if control else None)
    obj.update({name:aggregate(row[j] for row in paired) for j,name in enumerate(values)})
    phase.append(obj)
    for ax in (key[-2],"both"):combined[key[:-2]+(ax,)].append(obj)
summary=[];bykey={}
for key,group in sorted(combined.items()):
    x=dict(zip(dims[:-1],key),groups=len(group),measured_groups=sum(g['paired']>0 for g in group))
    for k in ("n","raw_n","smooth_n","paired","scaled_n","pass_raw","pass_smooth"):
        x[k]=sum(g[k] for g in group) if group[0][k]!=None else None
    for k in values:x[k]=aggregate([g[k] for g in group],median)
    x["poor_support"]=x["paired"]*2<x["n"]
    x["harm_flag"]=None
    bykey[key]=x;summary.append(x)
for key,x in bykey.items():
    if key[-1]!="both":continue
    parts=[bykey[key[:-1]+(axis,)] for axis in ("x","y")]
    if all(i["scaled_n"]*2>=i["n"] for i in parts):
        x["harm_flag"]=bool(x["scaled_change"]<=-.1 and x["scaled_error_change"]>0 and
                            all(i["scaled_change"]<0 and i["scaled_error_change"]>0 for i in parts))
    if key[:4]==("Ti","15.625","500","10"):
        print(key[4],x["paired"],x["raw"],x["smooth"],x['scaled_change'],x['harm_flag'])
save("phase",phase);save("summary",summary)
assert len(summary)==972
