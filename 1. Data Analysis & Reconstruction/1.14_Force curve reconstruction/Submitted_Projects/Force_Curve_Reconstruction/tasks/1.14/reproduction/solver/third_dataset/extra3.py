import pathlib; OUT=pathlib.Path(__file__).resolve().parent/"out"
import pickle,numpy as np
D=pickle.load(open(OUT/"score3_final.pkl","rb")); rng=np.random.default_rng(0)
for (q,tr),(out,PC,me) in D.items():
    if tr: continue
    ok=PC["ok"]; B=PC["row"][ok]//16; ix=[np.flatnonzero(B==b) for b in range(8)]; DR=[np.concatenate([ix[j] for j in rng.integers(0,8,8)]) for _ in range(300)]
    for lab in ("5%","10%","13","26"):
        if (lab,"W2") not in PC: continue
        for k in ("rmse","adhesion"):
            s=[]
            for nm in ("A1","W2"):
                x,y=PC[lab,nm][k][ok],PC[lab,"linear"][k][ok]; s.append(f"{nm}/linear %.2f (%.2f-%.2f)"%(np.median(x)/np.median(y),*np.percentile([np.median(x[j])/np.median(y[j]) for j in DR],[2.5,97.5])))
            x1=PC["rg"][ok]==1; s.append("small region W2:linear %.3g:%.3g"%tuple(np.median(PC[lab,n][k][ok][x1]) for n in("W2","linear")))
            print(q,lab,k," | ".join(s))
