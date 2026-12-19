"""Baseline level of the 12 Bruker maps (needs the maps read by second_dataset/reproduce.py). Level = mean of samples t=200..249 (tip far away)."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"second_dataset/code")); sys.dont_write_bytecode=True
from elib import *
print("map  group | median range nN | level % of range 5/50/95 | level nN median | row medians min..max % | within-row SD % | header keys with 'baseline'/'offset'")
for m in MAPS:
    d=load(m,True); F=d["F"]; R=np.median(np.ptp(F,axis=1)); l=F[:,199:249].mean(1)/R*100; r=d["row"]; rm=np.array([np.median(l[r==k]) for k in np.unique(r)])
    A,i=raw(m); c=i["lsb_V"]*i["sens"]*i["k"]
    print(f"{m:4s} {GROUP[m]} | {R:6.1f} | {np.percentile(l,5):7.2f} {np.median(l):7.2f} {np.percentile(l,95):7.2f} | {np.median(l)*R/100:7.2f} | {rm.min():7.2f} .. {rm.max():7.2f} | {np.median([l[r==k].std() for k in np.unique(r)]):.2f}",flush=True)
i=info("S0"); S=header(i["path"])
for s,d in S:
    for k,v in d.items():
        if any(q in k.lower() for q in ("baseline","backgr","defl offset","deflection offset","vert offset","bias")): print("  header",s,"|",k,":",v[:80])
