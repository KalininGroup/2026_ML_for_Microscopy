"""Applies RULE.md to run/accept.jsonl."""
import json,sys,collections
R=[json.loads(l) for l in open(sys.argv[1])]; g=collections.defaultdict(list)
for r in R: g[r["set"],r["task"],701<=r["seed"]<=705].append(r)
P={k:sum(r["ok"] for q in (True,False) for r in g[k,"raster_count",q]) for k in "AB"}; N={k:sum(len(g[k,"raster_count",q]) for q in (True,False)) for k in "AB"}
print("part 1, raster_count 701-714: A %d/%d  B %d/%d"%(P["A"],N["A"],P["B"],N["B"]))
T=["tem_autofocus","eucentric_height","center_c2_aperture","find_particles","raster_count"]; S={}
for k in "AB":
    s=[]
    for t in T:
        v=g[k,t,True]; n=len(v); assert n==5,(k,t,n); p=sum(r["ok"] for r in v)/n; m=sum(r["seconds"] for r in v)/n; s.append(p/(1+m/300)); print(" ",k,t,"%d/%d %.1f s %.3f"%(p*n,n,m,s[-1]))
    S[k]=sum(s)/5
print("part 2, score 701-705: A %.4f  B %.4f  difference %+.4f (at least -0.01 needed)"%(S["A"],S["B"],S["B"]-S["A"]))
print("VERDICT:","B (h/new)" if P["B"]>=P["A"] and S["B"]-S["A"]>=-0.01 else "A (e/new)")
