"""Secondary test: circular time shift and force scale, 15 points."""
from flib import *
m=int(sys.argv[1]); F,r=curves(); E={}; pick={}
def put(v,c,b,e):
    for k in KEYS: E.setdefault(f"{v}|{c}|{k}",np.full(len(F),np.nan))[b]=e[k]
C={"normal":(0,1.)}|{f"shift {s:+d}":(s,1.) for s in (-5,-3,-2,-1,1,2,3,5)}|{f"scale {g}":(0,g) for g in (.5,.8,1.25,2.)}
for f in range(7):
    tr=(r<10*f-5)|(r>=10*f+15); b=r//10==f; T=F[tr]; i=a.positions(m,T); w=positions_wide(m,T); u=uniform(m)
    M={v:(p,fit(T,p,md)) for v,p,md in (("A1",i,"plain"),("W1",i,"wide"),("W2",w,"wide"),("G1",i,"gate"))}
    for c,(s,g) in C.items():
        Q=np.roll(F[b],s,1)*g; put("linear",c,b,errors(lin(Q[:,u],u),Q))
        for v,(p,q) in M.items(): put(v,c,b,errors(q.predict(Q[:,p],p,q.sig),Q))
        for v,o in (("AL","G1"),("AL-W2","W2")):
            p,q=M[o]; R,ss,gg=align(q,Q[:,p],p); put(v,c,b,errors(R,Q)); pick.setdefault((v,c),[]).append((ss,round(float(gg),2)))
    print("fold",f,flush=True)
np.savez(OUT/f"shift_{m}.npz",r=r,**E)
V=("linear","A1","G1","W1","W2","AL","AL-W2"); G=lambda v,c,k:E[f"{v}|{c}|{k}"]; med=np.median; g5=r//5; ix=[np.flatnonzero(g5==j) for j in range(14)]; q=np.random.default_rng(0); DR=[np.concatenate([ix[j] for j in q.integers(0,14,14)]) for _ in range(1000)]
for k in KEYS[:3]:
    print("\n"+k+" median (p95)\n"+" "*12+"".join(f"{v:>14s}" for v in V))
    for c in C: print(f"{c:12s}"+"".join(f"{med(G(v,c,k)):7.2f} ({np.percentile(G(v,c,k),95):4.1f})" for v in V))
def ci(x,y): return tuple(np.percentile([med(x[s])-med(y[s]) for s in DR],[2.5,97.5]).round(2))
for v,o in (("A1","A1"),("W2","W2"),("AL","G1"),("AL-W2","W2")):
    print("\n"+v)
    ok=med(G(v,"normal","rmse"))-med(G(o,"normal","rmse"))<=.05
    for c in C:
        x=G(v,c,"rmse"); L=G("linear",c,"rmse"); n=G(v,"normal","rmse"); w=sum(med(x[r//10==f])<med(L[r//10==f]) for f in range(7)); ok&=c=="normal" or (w==7 and med(x)-med(n)<=.30)
        print(f"  {c:10s} minus own normal {med(x)-med(n):+.2f} {ci(x,n)} | minus linear {med(x)-med(L):+.2f} {ci(x,L)} folds {w}/7", pick.get((v,c),""))
    if v[:2]=="AL": print("  PLAN rule:","PASS" if ok else "FAIL")
