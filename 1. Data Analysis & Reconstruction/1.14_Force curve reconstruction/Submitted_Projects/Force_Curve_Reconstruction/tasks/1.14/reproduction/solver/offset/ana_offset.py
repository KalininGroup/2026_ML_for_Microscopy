import sys; from flib import *
m=sys.argv[1]; Z=np.load(OUT/f"offset_{m}.npz"); r=Z["r"]; V=[v for v in ("linear","A1","W1","W2","G1","S1","S2","S3") if f"{v}|normal|rmse" in Z and not np.isnan(Z[f"{v}|normal|rmse"]).any()]; print("complete versions",V)
cases=list(dict.fromkeys(k.split("|")[1] for k in Z.files if "|" in k)); g=r//5; ix=[np.flatnonzero(g==j) for j in range(14)]; q=np.random.default_rng(0); DR=[np.concatenate([ix[j] for j in q.integers(0,14,14)]) for _ in range(2000)]
med=np.median; G=lambda v,c,k:Z[f"{v}|{c}|{k}"]; memo={}
def bs(v,c,k):
    if (v,c,k) not in memo: x=G(v,c,k); memo[v,c,k]=np.array([med(x[s]) for s in DR])
    return memo[v,c,k]
def d(a,b,k): x=bs(*a,k)-bs(*b,k); return med(G(*a,k))-med(G(*b,k)),*np.percentile(x,[2.5,97.5])
for k in KEYS:
    print(f"\n{k}: median (95th percentile), % of range"); print(f"{'case':20s}"+"".join(f"{v:>15s}" for v in V))
    for c in cases: print(f"{c:20s}"+"".join(f"{med(G(v,c,k)):8.2f} ({np.percentile(G(v,c,k),95):4.1f})" for v in V))
wins=lambda v,c,k,w="linear",cw=None:sum(med(G(v,c,k)[r//10==f])<med(G(w,cw or c,k)[r//10==f]) for f in range(7))
print("\nversion minus A1 on normal data: difference [95 %], folds won; median of per-curve differences")
for v in V[2:]:
    print(f"{v}: "+" | ".join("%s %+.3f [%+.3f,%+.3f] %d/7 paired %+.3f"%(k,*d((v,"normal"),("A1","normal"),k),wins(v,"normal",k,"A1"),med(G(v,"normal",k)-G("A1","normal",k))) for k in KEYS))
print("\noffset case minus own normal; folds better than linear (rmse)")
for v in V[1:]:
    for c in cases[1:]: print(f"{v} {c:18s} "+" | ".join("%s %+.3f [%+.3f,%+.3f]"%(k,*d((v,c),(v,"normal"),k)) for k in KEYS[:3])+f" | beats linear {wins(v,c,'rmse')}/7, minus linear %+.2f [%+.2f,%+.2f]"%d((v,c),("linear",c),"rmse"))
print("\nPASS/FAIL against PLAN.md")
for v in V[1:]:
    o=[(d((v,c),(v,"normal"),k),k) for c in ("-25%","+25%") for k in KEYS[:3]]; c1=all((x[0]<=.05 and x[2]<=.10) if k=="rmse" else x[2]<=.05 for x,k in o)
    n=d((v,"normal"),("A1","normal"),"rmse"); c2=n[0]<=.05 and n[2]<=.10; c3=all(d((v,"normal"),("A1","normal"),k)[2]<=.05 for k in ("peak","adhesion")); c4=all(wins(v,c,"rmse")==7 for c in ("-25%","+25%"))
    print(v,dict(offset=bool(c1),normal_rmse=bool(c2),normal_peak_adh=bool(c3),beats_linear=bool(c4)),"PASS" if c1 and c2 and c3 and c4 else "FAIL")
