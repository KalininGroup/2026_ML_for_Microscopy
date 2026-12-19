"""Data: Si-C / C-C (local same-direction C-C reference, as a2.py) per Si environment, plus Si-Si for bonded pairs."""
import numpy as np, json
from scipy.spatial import cKDTree
L=np.load('coords_corrected.npy',allow_pickle=True)[()]; ks=sorted(L); a=json.load(open('scale.json'))['cc_px']
R=json.load(open('si_sites.json')); H={}
rot=None; out={}; rows={}
def refs(A):
    global rot
    p=A[:,:2]; c=A[:,2].astype(int); t=cKDTree(p); si=np.nonzero(c==1)[0]
    pr=t.query_pairs(1.3*a,output_type='ndarray'); v=p[pr[:,1]]-p[pr[:,0]]; d=np.linalg.norm(v,axis=1)
    ang=np.degrees(np.arctan2(v[:,0],v[:,1]))%180
    if rot is None:
        h,_=np.histogram(ang[(c[pr[:,0]]==0)&(c[pr[:,1]]==0)]%60,bins=60,range=(0,60)); rot=np.argmax(h)+0.5
    fam=(np.floor(((ang-rot+30)%180)/60)).astype(int); dsi=cKDTree(p[si]).query((p[pr[:,0]]+p[pr[:,1]])/2)[0]/a
    isCC=(c[pr[:,0]]==0)&(c[pr[:,1]]==0)
    return np.array([np.median(d[isCC&(fam==f)&(dsi>4)&(d>0.8*a)]) for f in range(3)]),t,p,c
cache={}
for r in R:
    k=ks[r['f']]
    if k not in cache: cache[k]=refs(L[k])
    ref,t,p,c=cache[k]; i=r['idx']
    nb=[j for j in t.query_ball_point(p[i],1.4*a) if j!=i]; nC=[j for j in nb if c[j]==0]
    nS=[j for j in t.query_ball_point(p[i],1.9*a) if j!=i and c[j]==1]
    if not nC: continue
    vv=p[nC]-p[i]; dd=np.linalg.norm(vv,axis=1); aa=np.degrees(np.arctan2(vv[:,0],vv[:,1]))%180; ff=(np.floor(((aa-rot+30)%180)/60)).astype(int)
    sic=float(np.mean(dd/ref[ff])); sisi=float(np.linalg.norm(p[nS[0]]-p[i])/np.mean(ref)) if len(nS)==1 else None
    env=None
    if r['cls']==0 and len(nC)==3 and not nS: env='lattice Si-C3'
    elif r['cls'] in (1,2) and len(nS)==1 and len(nC)==2 and sisi is not None and sisi<1.9: env='Si pair (Si-Si bonded), 3-fold'
    elif r['cls'] in (1,2) and len(nS)==1 and len(nC)==3 and sisi is not None and sisi<1.9: env='Si pair, Si with 3 C + Si (4 neighbours)'
    elif r['cls']==5 and len(nC)==2 and not nS: env='hole edge, 2-fold'
    if env: rows.setdefault(env,[]).append((sic,sisi))
for env,v in rows.items():
    X=np.array([x[0] for x in v]); out[env]=dict(n=len(X),SiC_over_CC=round(float(np.median(X)),3),sem=round(float(1.2533*X.std()/np.sqrt(len(X))),3))
    S=[x[1] for x in v if x[1] is not None]
    if S: out[env]['SiSi_over_CC']=round(float(np.median(S)),3)
json.dump(out,open('env/data_env.json','w'),indent=1); print(json.dumps(out,indent=1))
