"""Edge-Si geometry in the data: two nearest C (local C-C reference, as a2.py) and C-Si-C angle."""
import numpy as np, json
from scipy.spatial import cKDTree
L=np.load('coords_corrected.npy',allow_pickle=True)[()]; ks=sorted(L); a=json.load(open('scale.json'))['cc_px']
R=json.load(open('si_sites.json'))
out={}
def refs(A,rot):
    p=A[:,:2]; c=A[:,2].astype(int); t=cKDTree(p); si=np.nonzero(c==1)[0]
    pr=t.query_pairs(1.3*a,output_type='ndarray'); v=p[pr[:,1]]-p[pr[:,0]]; d=np.linalg.norm(v,axis=1)
    ang=np.degrees(np.arctan2(v[:,0],v[:,1]))%180; fam=(np.floor(((ang-rot+30)%180)/60)).astype(int)
    dsi=cKDTree(p[si]).query((p[pr[:,0]]+p[pr[:,1]])/2)[0]/a
    isCC=(c[pr[:,0]]==0)&(c[pr[:,1]]==0)
    return np.array([np.median(d[isCC&(fam==f)&(dsi>4)&(d>0.8*a)]) for f in range(3)]),t,p,c
# lattice rotation as a2.py
A=L[ks[0]]; p=A[:,:2]; c=A[:,2].astype(int); t=cKDTree(p); pr=t.query_pairs(1.3*a,output_type='ndarray'); v=p[pr[:,1]]-p[pr[:,0]]
ang=np.degrees(np.arctan2(v[:,0],v[:,1]))%180; h,_=np.histogram(ang[(c[pr[:,0]]==0)&(c[pr[:,1]]==0)]%60,bins=60,range=(0,60)); rot=np.argmax(h)+0.5
cache={}
res={k:[] for k in (0,5)}
for r in R:
    if r['cls'] not in (0,5) or r['nSi_near']>0: continue
    fi=r['f']; k=ks[fi] if isinstance(fi,int) else fi
    if k not in cache: cache[k]=refs(L[k],rot)
    ref,t,p,c=cache[k]; i=r['idx']
    d,j=t.query(p[i],k=6); sel=[(dd,jj) for dd,jj in zip(d[1:],j[1:]) if c[jj]==0][:3]
    vv=np.array([p[jj]-p[i] for _,jj in sel]); dd=np.linalg.norm(vv,axis=1)
    aa=np.degrees(np.arctan2(vv[:,0],vv[:,1]))%180; ff=(np.floor(((aa-rot+30)%180)/60)).astype(int)
    rel=dd/ref[ff]
    cosang=np.dot(vv[0],vv[1])/dd[0]/dd[1]; th=np.degrees(np.arccos(np.clip(cosang,-1,1)))
    res[r['cls']].append([rel[0],rel[1],rel[2],th])
for k,name in [(0,'lattice Si-C3'),(5,'edge Si')]:
    X=np.array(res[k]); n=len(X)
    out[name]=dict(n=n,b1=np.round(np.median(X[:,0]),3),b2=np.round(np.median(X[:,1]),3),b3=np.round(np.median(X[:,2]),3),
        mean_b12=round(float(np.median(X[:,:2])),3),sem_b12=round(float(1.2533*X[:,:2].std()/np.sqrt(2*n)),3),
        angle=round(float(np.median(X[:,3])),1),angle_iqr=np.round(np.percentile(X[:,3],[25,75]),1).tolist(),
        frac_b3_lt_1p3=round(float((X[:,2]<1.3).mean()),2), b2_hist=np.histogram(X[:,1],bins=[0.8,1,1.1,1.2,1.3,1.4,1.6,2.0])[0].tolist())
    if k==5: np.save('edge/edge_data.npy',X)
print(json.dumps(out,indent=1,default=float)); json.dump(out,open('edge/e4_data.json','w'),indent=1,default=float)
