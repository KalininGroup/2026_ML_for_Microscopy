import pathlib; OUT=pathlib.Path(__file__).resolve().parent/"out"
import pickle,numpy as np
D=pickle.load(open(OUT/"score3_final.pkl","rb"))|pickle.load(open(OUT/"score3_dev.pkl","rb"))
for k in ("rel","rmse","adhesion","work","peak"):
    print("\n"+k)
    for (q,tr),(out,PC,me) in D.items():
        for lab in ("5%","10%","25%","13","26"):
            g=lambda nm:[o[k] for o in out if o["lab"]==lab and o["method"]==nm]; r0=lambda nm:[o[k] for o in out if o["lab"]==lab and o["method"]==nm and o["rep"]==0]
            print(q,tr or "",lab.rjust(4),[o["m"] for o in out if o["lab"]==lab][0]," ".join(f"{n} {np.mean(g(n)):.3g}" for n in ("linear","cubic","T2","GW","A1","W2") if g(n)),"| GW draw0 %.3g wins/lin %d cub %d T2 %d"%(r0("GW")[0],*[sum(x<y for x,y in zip(g("GW"),g(b))) for b in("linear","cubic","T2")]))
