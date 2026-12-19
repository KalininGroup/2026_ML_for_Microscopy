"""LPS depletion: dc/dt = -kdig*K(t)/(L0*lps), landings ~ c(t).
K(t) = total bonds on the surface (v2, divided by label_fraction). Poisson fit
per condition with a free amplitude per movie: landings = A_m*(1 - beta*X), beta = kdig/L0."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
D=Path(sys.argv[1]); A=Path(__file__).resolve().parent
v=pd.read_csv(A/"huella_por_ventana.csv"); cs=pd.read_csv(D/"conditions.csv").set_index("condition_id")
mv=pd.concat([pd.read_csv(D/c/"movies.csv") for c in("data","examples_kinetics","examples_bonds")]).set_index("movie_id")
v["lab"]=v.movie_id.map(mv.label_fraction); v["n"]=(v.aterrizajes*v.lab).round()
v["K"]=v.k_medio*v.pasos*v.dt/v.lab/v.condicion.map(cs.rel_lps_conc)      # bonds*s / lps
v=v.sort_values(["movie_id","ventana"]); v["X"]=v.groupby("movie_id").K.cumsum()-v.K/2
def nll(b,g):
    s=0
    for _,m in g.groupby("movie_id"):
        c=np.clip(1-b*m.X.to_numpy(),1e-3,None); n=m.n.to_numpy(); mu=n.sum()*c/c.sum(); s-=(n*np.log(mu)-mu).sum()
    return s
def ajuste(g):
    mx=1/g.X.max(); bs=np.linspace(-1.5*mx,.98*mx,1200); L=np.array([nll(b,g) for b in bs]); ok=bs[L<L.min()+1.92]
    return bs[L.argmin()],ok.min(),ok.max()
est=pd.read_csv(A.parent/"salidas/v2/crudas.csv") if (A.parent/"salidas/v2/crudas.csv").exists() else None
import json,glob
p=pd.DataFrame([json.load(open(f)) for c in("data","examples_kinetics","examples_bonds") for f in glob.glob(str(A.parent/f"salidas/v2/{c}/params/*.json"))]).set_index("movie_id")
v["suma"]=v.movie_id.map(p.koff_kdig)*1.111
ver=pd.read_csv(D/"examples_kinetics/kinetics.csv").set_index("movie_id")
f=[]
for c,g in v.groupby("condicion"):
    b,lo,hi=ajuste(g); f.append(dict(cond=c,beta=b,lo=lo,hi=hi,X_fin=g.groupby("movie_id").X.max().median(),suma=g.groupby("movie_id").suma.first().median(),n=int(g.n.sum())))
f=pd.DataFrame(f).set_index("cond")
L0=np.mean([(ver.kdig["SAUJ7P"]/f.beta["C09"]),(ver.kdig["X6BIQ3"]/f.beta["C06"])])
print("L0 from C09 and C06:",ver.kdig["SAUJ7P"]/f.beta["C09"],ver.kdig["X6BIQ3"]/f.beta["C06"])
for k in("beta","lo","hi"): f["kdig_"+k]=f[k]*L0
f["frac"]=f.kdig_beta/f.suma; f["frac_lo"]=f.kdig_lo/f.suma; f["frac_hi"]=f.kdig_hi/f.suma
print(f[["n","X_fin","suma","kdig_beta","kdig_lo","kdig_hi","frac","frac_lo","frac_hi"]].round(4).to_string())
f.to_csv(A/"agotamiento.csv")
