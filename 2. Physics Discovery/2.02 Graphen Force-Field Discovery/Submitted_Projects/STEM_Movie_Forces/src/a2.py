"""Local-reference measurements (cancel scan distortion): each bond is divided by the median C-C bond of the same direction family in the same frame, far from Si."""
import numpy as np, json
from scipy.spatial import cKDTree
L=np.load('coords_corrected.npy',allow_pickle=True)[()]; ks=sorted(L); S=json.load(open('scale.json')); a=S['cc_px']; sc=S['scale_nm_per_px']
fam_of=lambda v: (np.round((np.degrees(np.arctan2(v[...,0],v[...,1]))%180)/60).astype(int))%3   # nearest of 0/60/120 deg bins after rotation
out={}; sic={3:[],4:[]}; prof=[]; si_rec=[]; rot=None
for fi,k in enumerate(ks):
    A=L[k]; p=A[:,:2]; c=A[:,2].astype(int); t=cKDTree(p); si=np.nonzero(c==1)[0]
    pr=t.query_pairs(1.3*a,output_type='ndarray'); v=p[pr[:,1]]-p[pr[:,0]]; d=np.linalg.norm(v,axis=1)
    ang=np.degrees(np.arctan2(v[:,0],v[:,1]))%180
    if rot is None:   # lattice orientation from frame 0
        h,_=np.histogram(ang[(c[pr[:,0]]==0)&(c[pr[:,1]]==0)]%60,bins=60,range=(0,60)); rot=np.argmax(h)+0.5
    fam=(np.floor(((ang-rot+30)%180)/60)).astype(int)
    dsi=cKDTree(p[si]).query((p[pr[:,0]]+p[pr[:,1]])/2)[0]/a if len(si) else np.full(len(pr),99.)
    isCC=(c[pr[:,0]]==0)&(c[pr[:,1]]==0)
    ref=np.array([np.median(d[isCC&(fam==f)&(dsi>4)&(d>0.8*a)]) for f in range(3)])
    rel=d/ref[fam]
    for b0,b1 in [(0,1),(1,1.5),(1.5,2),(2,2.5),(2.5,3),(3,4),(4,6),(6,99)]:
        m=isCC&(dsi>=b0)&(dsi<b1)&(d>0.8*a); prof.append((b0,b1,rel[m]))
    for i in si:
        nb=[j for j in t.query_ball_point(p[i],1.4*a) if j!=i and c[j]==0]; nloc=len(t.query_ball_point(p[i],3*a))
        if nloc<15 or len(nb) not in (3,4): si_rec.append((fi,int(i),-1)); continue
        vv=p[nb]-p[i]; dd=np.linalg.norm(vv,axis=1); aa=np.degrees(np.arctan2(vv[:,0],vv[:,1]))%180; ff=(np.floor(((aa-rot+30)%180)/60)).astype(int)
        sic[len(nb)]+=list(dd/ref[ff]); si_rec.append((fi,int(i),len(nb)))
for kk,vv in sic.items():
    vv=np.array(vv)
    if len(vv): out[f'Si-C projected / C-C, {kk}-fold Si']=dict(n_bonds=len(vv),median=round(float(np.median(vv)),3),sem=round(float(1.2533*vv.std()/np.sqrt(len(vv))),3),nm=round(float(np.median(vv)*0.142),4))
P=[]
for b0,b1 in [(0,1),(1,1.5),(1.5,2),(2,2.5),(2.5,3),(3,4),(4,6),(6,99)]:
    v=np.concatenate([r for (x0,x1,r) in prof if x0==b0]); P.append(dict(r_from_Si_in_CC=f'{b0}-{b1}',n=len(v),median=round(float(np.median(v)),4),sem=round(float(1.2533*v.std()/np.sqrt(len(v))),4)))
out['C-C bond / far C-C vs distance from Si']=P
cls=np.array([r[2] for r in si_rec]); out['Si sites (all frames)']=dict(three_fold=int((cls==3).sum()),four_fold=int((cls==4).sum()),edge_or_other=int((cls==-1).sum()))
json.dump(out,open('a2.json','w'),indent=1); print(json.dumps(out,indent=1)); np.save('si_rec.npy',np.array(si_rec))
