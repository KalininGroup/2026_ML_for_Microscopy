"""Cut 2-D data patches (R = 10 A) around Si sites of four environments; coordinates in units of the local C-C length."""
import numpy as np, json
from scipy.spatial import cKDTree
L=np.load('coords_corrected.npy',allow_pickle=True)[()]; ks=sorted(L); a=json.load(open('scale.json'))['cc_px']
R=json.load(open('si_sites.json')); rng=np.random.default_rng(0)
exec(open('env/data_env.py').read().split("cache={}")[0].split("R=json.load")[0])   # nothing heavy
def ccref(p,c):
    t=cKDTree(p); pr=t.query_pairs(1.3*a,output_type='ndarray'); d=np.linalg.norm(p[pr[:,1]]-p[pr[:,0]],axis=1)
    m=(c[pr[:,0]]==0)&(c[pr[:,1]]==0)&(d>0.8*a); return float(np.median(d[m]))
def env_of(r,p,c,t,i):
    nb=[j for j in t.query_ball_point(p[i],1.4*a) if j!=i]; nC=[j for j in nb if c[j]==0]
    nS=[j for j in t.query_ball_point(p[i],1.9*a) if j!=i and c[j]==1]
    # hole-edge distance (groups of >=6 under-coordinated atoms) for the 'next to a hole' class
    if r['cls']==0 and len(nC)==3 and not nS: return 'lattice'
    if r['cls'] in (1,2) and len(nS)==1 and len(nC)==2: return 'pair'
    if r['cls']==5 and len(nC)==2 and not nS: return 'edge'
    return None
import scipy.sparse as sp, scipy.sparse.csgraph as cg
P={'lattice':[],'near_hole':[],'pair':[],'edge':[]}; cache={}
for r in R:
    k=ks[r['f']]
    if k not in cache:
        A=L[k]; p=A[:,:2]; c=A[:,2].astype(int); t=cKDTree(p)
        deg=np.array([len(t.query_ball_point(p[i],1.3*a))-1 for i in range(len(p))]); ed=np.nonzero(deg<3)[0]
        pe=cKDTree(p[ed]).query_pairs(1.6*a,output_type='ndarray'); n=len(ed)
        G=sp.coo_matrix((np.ones(len(pe)),(pe[:,0],pe[:,1])),shape=(n,n)); _,lab=cg.connected_components(G,directed=False); sz=np.bincount(lab)
        cache[k]=(p,c,t,ccref(p,c),cKDTree(p[ed[sz[lab]>=6]]))
    p,c,t,ref,het=cache[k]; i=r['idx']; e=env_of(r,p,c,t,i)
    if e=='lattice' and het.query(p[i])[0]/a<2.0: e='near_hole'
    if e is None: continue
    if np.any(np.abs(p[i]-np.array([0,0]))<10.5*a/1.42) or np.any(p[i]>512-10.5*a/1.42): continue   # away from the frame border
    idx=t.query_ball_point(p[i],10.0/1.42*ref)
    xy=(p[idx]-p[i])/ref; sym=['Si' if c[j]==1 else 'C' for j in idx]
    P[e].append(dict(frame=int(r['f']),site=int(i),si=int(idx.index(i)),xy=np.round(xy,4).tolist(),sym=sym))
out={}
for e,v in P.items():
    sel=rng.choice(len(v),min(30,len(v)),replace=False); out[e]=[v[s] for s in sorted(sel)]
    print(e,len(v),'->',len(out[e]),'patches, atoms', int(np.mean([len(x['sym']) for x in out[e]])))
json.dump(out,open('lift/patches.json','w'))
