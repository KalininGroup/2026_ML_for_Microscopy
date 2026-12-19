"""Tables and pass/fail of PLAN2.md. Usage: ana3.py dev|final"""
import pathlib; OUT=pathlib.Path(__file__).resolve().parent/"out"
import pickle,sys,numpy as np
D=pickle.load(open(OUT/f"score3_{sys.argv[1]}.pkl","rb")); KS=("rmse","adhesion","work","peak"); U=dict(rmse="nN",adhesion="nN",work="aJ",peak="nN"); rng=np.random.default_rng(0); P={}
for (q,tr),(out,PC,meta) in D.items():
    print(f"\n##### {q}"+(f" (50 curves taken from {tr})" if tr else "")); print({k:(np.round(v,3).tolist() if isinstance(v,(list,float)) else v) for k,v in meta.items()})
    labs=list(dict.fromkeys(o["lab"] for o in out)); ok=PC["ok"]; B=PC["row"][ok]//16; ix=[np.flatnonzero(B==b) for b in range(8)]; DR=[np.concatenate([ix[j] for j in rng.integers(0,8,8)]) for _ in range(2000)]
    for lab in labs:
        g=lambda nm,k:[o[k] for o in out if o["lab"]==lab and o["method"]==nm]; ns=[n for n in ("linear","cubic","T2","GW","A1","W2") if g(n,"rmse")]; m=[o["m"] for o in out if o["lab"]==lab][0]; line=[]
        print(f" {lab} = {m} points of {meta['N']}: "+" | ".join(f"{k} {U[k]}: "+", ".join(f"{n} {np.mean(g(n,k)):.3g}" for n in ns) for k in KS)+" | rel RMSE %: "+", ".join(f"{n} {np.mean(g(n,'rel')):.2f}" for n in ns)+" | r adhesion: "+", ".join(f"{n} {np.mean(g(n,'r_adh')):.2f}" for n in ns))
        print("      p95 rmse/adh: "+", ".join(f"{n} {np.mean(g(n,'rmse_p95')):.3g}/{np.mean(g(n,'adhesion_p95')):.3g}" for n in ns)+" | regions (large / small) GW:linear rmse "+" ; ".join(f"{np.mean(g('GW','rmse'+z)):.3g}:{np.mean(g('linear','rmse'+z)):.3g}" for z in("_r0","_r1"))+" adhesion "+" ; ".join(f"{np.mean(g('GW','adhesion'+z)):.3g}:{np.mean(g('linear','adhesion'+z)):.3g}" for z in("_r0","_r1"))+" | all-pixel rmse GW:linear %.3g:%.3g"%(np.mean(g("GW","rmse_all")),np.mean(g("linear","rmse_all"))))
        ci={}
        for base in ("linear","cubic","T2"):
            for k in ("rmse","adhesion","work"):
                x,y=PC[lab,"GW"][k][ok],PC[lab,base][k][ok]; r=[np.median(x[s])/np.median(y[s]) for s in DR]; ci[base,k]=(np.median(x)/np.median(y),*np.percentile(r,[2.5,97.5])); line.append(f"{base[:3]} {k[:4]} %.2f (%.2f-%.2f)"%ci[base,k])
        wins={k:sum(x<y for x,y in zip(g("GW",k),g("linear",k))) for k in ("rmse","adhesion")}; t2=sum(x<y for x,y in zip(g("GW","rmse"),g("T2","rmse"))); cu={k:sum(x<y for x,y in zip(g("GW",k),g("cubic",k))) for k in ("rmse","adhesion")}
        ps=wins["rmse"]==5 and wins["adhesion"]==5 and ci["linear","rmse"][2]<1 and ci["linear","adhesion"][2]<1 and t2==5; P[q,tr,lab]=ps
        print("      GW / other: "+" | ".join(line)); print(f"      draws won vs linear {wins}, vs cubic {cu}, vs T2 rmse {t2} -> {'PASS' if ps else 'FAIL'}")
print("\nSUMMARY"); 
for k,v in P.items(): print(k,"PASS" if v else "FAIL")
