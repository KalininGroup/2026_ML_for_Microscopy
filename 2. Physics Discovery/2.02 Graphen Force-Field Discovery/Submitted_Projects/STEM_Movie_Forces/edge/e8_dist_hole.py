"""Does the lattice-Si bond geometry depend on distance to the nearest hole edge?
Lattice Si = 3 C within 1.4 bonds, no other Si within 2.5 bonds, >=15 atoms within 3 bonds (as a2.py).
Si-C / C-C and first-ring C-C (bond midpoint 1-1.5 bonds from Si), each over the local same-direction C-C reference,
binned by distance from Si to the nearest under-coordinated atom (hole edge / defect)."""
import numpy as np, json, sys
MINC=int(sys.argv[1]) if len(sys.argv)>1 else 6
from scipy.spatial import cKDTree
L=np.load('coords_corrected.npy',allow_pickle=True)[()]; ks=sorted(L); a=json.load(open('scale.json'))['cc_px']
rot=None; rows=[]; ring=[]
for k in ks:
    A=L[k]; p=A[:,:2]; c=A[:,2].astype(int); t=cKDTree(p); si=np.nonzero(c==1)[0]
    pr=t.query_pairs(1.3*a,output_type='ndarray'); v=p[pr[:,1]]-p[pr[:,0]]; d=np.linalg.norm(v,axis=1)
    ang=np.degrees(np.arctan2(v[:,0],v[:,1]))%180
    if rot is None:
        h,_=np.histogram(ang[(c[pr[:,0]]==0)&(c[pr[:,1]]==0)]%60,bins=60,range=(0,60)); rot=np.argmax(h)+0.5
    fam=(np.floor(((ang-rot+30)%180)/60)).astype(int)
    dsi=cKDTree(p[si]).query((p[pr[:,0]]+p[pr[:,1]])/2)[0]/a
    isCC=(c[pr[:,0]]==0)&(c[pr[:,1]]==0); ref=np.array([np.median(d[isCC&(fam==f)&(dsi>4)&(d>0.8*a)]) for f in range(3)])
    nb=t.query_ball_point(p,1.3*a); deg=np.array([sum(1 for j in l if j!=i and np.linalg.norm(p[j]-p[i])>0.7*a) for i,l in enumerate(nb)])
    ed=np.nonzero(deg<3)[0]
    # keep only edge atoms in connected groups of >= MINC (hole perimeters, not single missed atoms)
    import scipy.sparse.csgraph as cg, scipy.sparse as sp
    pe=cKDTree(p[ed]).query_pairs(1.6*a,output_type='ndarray')
    n=len(ed); G_=sp.coo_matrix((np.ones(len(pe)),(pe[:,0],pe[:,1])),shape=(n,n)) if len(pe) else sp.coo_matrix((n,n))
    nc,lab=cg.connected_components(G_,directed=False); sz=np.bincount(lab)
    edge_all=p[ed]; edge=p[ed[sz[lab]>=MINC]] if (sz>=MINC).any() else p[ed]; et=cKDTree(edge); eta=cKDTree(edge_all)
    mid=(p[pr[:,0]]+p[pr[:,1]])/2
    for i in si:
        nC=[j for j in t.query_ball_point(p[i],1.4*a) if j!=i and c[j]==0]; nS=[j for j in t.query_ball_point(p[i],2.5*a) if j!=i and c[j]==1]
        if len(nC)!=3 or nS or len(t.query_ball_point(p[i],3*a))<15: continue
        de=et.query(p[i])[0]/a; de_all=eta.query(p[i])[0]/a
        vv=p[nC]-p[i]; dd=np.linalg.norm(vv,axis=1); aa=np.degrees(np.arctan2(vv[:,0],vv[:,1]))%180; ff=(np.floor(((aa-rot+30)%180)/60)).astype(int)
        rows.append((de,float(np.mean(dd/ref[ff])),de_all))
        dm=np.linalg.norm(mid-p[i],axis=1)/a; m=isCC&(dm>=1)&(dm<1.5)&(d>0.8*a)
        for x in d[m]/ref[fam[m]]: ring.append((de,x))
R=np.array(rows); G=np.array(ring); out={'n_site_frames':len(R)}
bins=[(0,2),(2,3),(3,4),(4,6),(6,99)]
out['dist_to_hole_edge_percentiles']=np.round(np.percentile(R[:,0],[0,25,50,75,100]),2).tolist(); out['dist_to_any_undercoord_percentiles']=np.round(np.percentile(R[:,2],[0,25,50,75,100]),2).tolist()
for lo,hi in bins:
    m=(R[:,0]>=lo)&(R[:,0]<hi); g=(G[:,0]>=lo)&(G[:,0]<hi)
    out[f'edge {lo}-{hi} bonds']=dict(n_Si=int(m.sum()),SiC_ratio=round(float(R[m,1].mean()),4) if m.sum() else None,sem=round(float(R[m,1].std()/np.sqrt(max(m.sum(),1))),4),
        first_ring_pct=round(float((G[g,1].mean()-1)*100),2) if g.sum() else None,ring_sem_pct=round(float(G[g,1].std()/np.sqrt(max(g.sum(),1))*100),2),n_ring=int(g.sum()))
from scipy.stats import spearmanr
out['spearman_SiC_vs_edge_dist']=[round(x,3) for x in spearmanr(R[:,0],R[:,1])]
print(json.dumps(out,indent=1)); json.dump(out,open(f'edge/e8_dist_hole_MINC{MINC}.json','w'),indent=1)
