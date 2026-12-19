"""Si dynamics from the movie: per-frame Si environments (descriptors) + frame-to-frame Si moves."""
import numpy as np, json
from scipy.spatial import cKDTree
L=np.load('coords_corrected.npy',allow_pickle=True)[()]; ks=sorted(L); a=json.load(open('scale.json'))['cc_px']
rows=[]
for fi,k in enumerate(ks):
    A=L[k]; p=A[:,:2]; c=A[:,2].astype(int); t=cKDTree(p); si=np.nonzero(c==1)[0]
    if len(si)==0: continue
    tsi=cKDTree(p[si])
    for i in si:
        d,j=t.query(p[i],k=7); d=d[1:]/a; j=j[1:]
        v=p[j[:4]]-p[i]; ang=np.sort(np.degrees(np.arctan2(v[:,0],v[:,1]))%360); gap=np.diff(np.r_[ang,ang[0]+360]).max()
        nloc=len(t.query_ball_point(p[i],3*a)); nsi=len(tsi.query_ball_point(p[i],2.5*a))-1
        nC=sum(1 for jj in t.query_ball_point(p[i],1.4*a) if jj!=i and c[jj]==0)
        rows.append(dict(f=fi,idx=int(i),x=float(p[i,1]),y=float(p[i,0]),d1=d[0],d2=d[1],d3=d[2],d4=d[3],d5=d[4],gap=float(gap),nloc=nloc,nSi_near=nsi,nC_bonded=nC))
json.dump(rows,open('si_sites.json','w'),default=float); print('Si site-frames',len(rows))
# frame-to-frame linking (global drift removed using all atoms)
moves=[]
for f0,f1 in zip(range(len(ks)-1),range(1,len(ks))):
    p0=L[ks[f0]][:,:2]; p1=L[ks[f1]][:,:2]; dd,jj=cKDTree(p1).query(p0); m=dd<0.3*a; sh=np.median(p1[jj[m]]-p0[m],0)
    s0=[r for r in rows if r['f']==f0]; s1=[r for r in rows if r['f']==f1]
    if not s0 or not s1: continue
    P1=np.array([[r['y'],r['x']] for r in s1]); t1=cKDTree(P1)
    for r in s0:
        d,j=t1.query(np.array([r['y'],r['x']])+sh); moves.append(dict(f=f0,d=float(d/a),from_=r,to=s1[j]))
D=np.array([m['d'] for m in moves])
cats={'stay (<0.4)':(D<0.4),'hop to neighbour site (0.6-1.4)':(D>=0.6)&(D<1.4),'in between (0.4-0.6)':(D>=0.4)&(D<0.6),'2nd-neighbour hop (1.4-2.0)':(D>=1.4)&(D<2.0),'lost / far (>=2)':(D>=2)}
print({k:int(v.sum()) for k,v in cats.items()})
h,e=np.histogram(D,bins=np.arange(0,3.01,0.1)); print('move histogram (C-C units):'); [print(f'{x:.1f} {"#"*int(n/4)} {n}') for x,n in zip(e[:-1],h)]
json.dump(moves,open('si_moves.json','w'),default=float)
