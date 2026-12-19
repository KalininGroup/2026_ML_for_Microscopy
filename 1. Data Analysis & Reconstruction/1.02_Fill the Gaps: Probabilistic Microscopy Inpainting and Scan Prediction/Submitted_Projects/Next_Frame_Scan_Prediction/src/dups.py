"""Phase 0: near-duplicate / same-scene search across groups (leakage check).
Correlation of 25x25-ish thumbnails, maximised over small shifts via FFT cross-correlation."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from skimage.transform import resize
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R/"starter_kit")); import scar
d=pd.read_csv(R/"results/inventory.csv")
def grp(r):
    f=r.file
    if f.startswith("2020"): return "A_"+f[:10]
    if f.startswith("2022"): return "E_2022"
    if "(" in f: return "C_(2)"
    return "B_NNN" if r["shape"]=="200x300" else "D_NN"
d["g"]=d.apply(grp,axis=1)
T=[]
for f in d.file:
    a=np.asarray(scar.read_image(R/"data/raw/Images"/f),float); a=a if a.ndim==2 else a.mean(-1)
    a=np.argsort(np.argsort(resize(a,(64,64),anti_aliasing=True).ravel())).reshape(64,64).astype(float)  # rank: robust to contrast
    T.append((a-a.mean())/a.std())
T=np.array(T); X=T.reshape(len(T),-1); C=X@X.T/X.shape[1]; np.fill_diagonal(C,0)
gs=sorted(d.g.unique()); g=d.g.values
print("max same-position rank correlation between groups")
M=pd.DataFrame([[C[np.ix_(g==a,g==b)].max() for b in gs] for a in gs],gs,gs); print(M.round(2).to_string())
for a,b in [("B_NNN","A"),("C_(2)","A"),("B_NNN","C_(2)"),("D_NN","A")]:
    ia=np.where(d.g.str.startswith(a))[0]; ib=np.where(d.g.str.startswith(b))[0]; S=C[np.ix_(ia,ib)]
    for k in np.argsort(S.ravel())[::-1][:3]:
        i,j=np.unravel_index(k,S.shape); print(a,b,d.file[ia[i]],d.file[ib[j]],S[i,j].round(3))
