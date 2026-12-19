"""Strain profile around interior 3-fold Si only (same definition as the models), local per-family reference, scan distortion removed."""
import numpy as np, json
from scipy.spatial import cKDTree
L=np.load('coords_corrected.npy',allow_pickle=True)[()]; ks=sorted(L); a=json.load(open('scale.json'))['cc_px']
bins=[(0,1),(1,1.5),(1.5,2),(2,2.5),(2.5,3),(3,4),(4,6),(6,99)]; acc={b:[] for b in bins}; rot=None; nsi=0
for fi,k in enumerate(ks):
    A=L[k]; p=A[:,:2]; c=A[:,2].astype(int); t=cKDTree(p); si=np.nonzero(c==1)[0]
    if len(si)==0: continue
    good=[]
    for i in si:
        nb=[j for j in t.query_ball_point(p[i],1.4*a) if j!=i]
        if len(t.query_ball_point(p[i],3*a))>=15 and len(nb)==3 and all(c[j]==0 for j in nb): good.append(i)
    pr=t.query_pairs(1.3*a,output_type='ndarray'); pr=pr[(c[pr[:,0]]==0)&(c[pr[:,1]]==0)]
    v=p[pr[:,1]]-p[pr[:,0]]; d=np.linalg.norm(v,axis=1); ang=np.degrees(np.arctan2(v[:,0],v[:,1]))%180
    if rot is None: h,_=np.histogram(ang%60,bins=60,range=(0,60)); rot=np.argmax(h)+0.5
    fam=(np.floor(((ang-rot+30)%180)/60)).astype(int); mid=(p[pr[:,0]]+p[pr[:,1]])/2
    dall=cKDTree(p[si]).query(mid)[0]/a                      # distance to ANY Si
    ref=np.array([np.median(d[(fam==f)&(dall>4)&(d>0.8*a)]) for f in range(3)]); rel=d/ref[fam]
    if not good: continue
    nsi+=len(good)
    dg=cKDTree(p[good]).query(mid)[0]/a
    # keep bonds whose nearest Si is a good 3-fold one (other Si farther than 4 bonds)
    keep=(d>0.8*a)&(np.abs(dg-dall)<1e-6)|((d>0.8*a)&(dall>4))
    for b in bins:
        m=keep&(dg>=b[0])&(dg<b[1]); acc[b]+=list(rel[m])
prof=[dict(r_from_Si_in_CC=f'{b[0]}-{b[1]}',n=len(acc[b]),median=round(float(np.median(acc[b])),4) if acc[b] else None,sem=round(float(1.2533*np.std(acc[b])/np.sqrt(max(len(acc[b]),1))),4)) for b in bins]
print('3-fold Si sites used (all frames):',nsi); [print(x) for x in prof]
json.dump(dict(n_si_sites=nsi,profile=prof),open('a3_profile_3fold.json','w'),indent=1)
