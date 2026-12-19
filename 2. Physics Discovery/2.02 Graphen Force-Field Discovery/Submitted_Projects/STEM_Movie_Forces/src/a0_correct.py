"""Scan-distortion correction. Graphene's three bond families must have equal length; solve the metric G = T^T T exactly from the three measured families."""
import numpy as np, json
from scipy.spatial import cKDTree
from scipy.linalg import sqrtm
from scipy.ndimage import uniform_filter1d
L=np.load('3DStack13-1-coord.npy',allow_pickle=True)[()]; ks=sorted(L)
def fams(L):
    V=[]
    for k in ks:
        A=L[k]; p=A[:,:2]; c=A[:,2]; pr=cKDTree(p).query_pairs(11.5,output_type='ndarray'); pr=pr[(c[pr[:,0]]==0)&(c[pr[:,1]]==0)]
        v=p[pr[:,1]]-p[pr[:,0]]; n=np.linalg.norm(v,axis=1); V.append(v[(n>7.5)&(n<10.5)])
    V=np.concatenate(V); ang=np.degrees(np.arctan2(V[:,0],V[:,1]))%180
    h,_=np.histogram(ang,bins=180,range=(0,180)); hs=uniform_filter1d(h.astype(float),9,mode='wrap'); pk=[]
    for i in np.argsort(hs)[::-1]:
        if all(min(abs(i-j),180-abs(i-j))>30 for j in pk): pk.append(i)
        if len(pk)==3: break
    out=[]
    for p0 in sorted(pk):
        dd=np.minimum(np.abs(ang-p0),180-np.abs(ang-p0)); m=dd<8; w=V[m]; w=w*np.sign(w@np.array([np.sin(np.radians(p0)),np.cos(np.radians(p0))]))[:,None]
        out.append(np.median(w,0))
    return np.array(out)
F=fams(L); l=np.linalg.norm(F,axis=1); a=l.mean(); print('raw family lengths',l.round(3))
# unknown G=[[g11,g12],[g12,g22]]: v^T G v = a^2 for each family vector v (row,col)
S=np.sign(np.linalg.det(np.c_[F[0],F[1]])); W=[F[0]+F[1] if abs(np.dot(F[0],F[1]))<0 else F[0]-F[1],F[1]-F[2],F[0]-F[2]]
P=[F[i]-F[j] for i in range(3) for j in range(3) if i<j]+[F[i]+F[j] for i in range(3) for j in range(3) if i<j]
P=sorted(P,key=lambda v: abs(np.linalg.norm(v)-np.sqrt(3)*a))[:3]
A=np.array([[v[0]**2,2*v[0]*v[1],v[1]**2] for v in list(F)+P]); bvec=np.r_[np.full(3,a**2),np.full(3,3*a**2)]; g=np.linalg.lstsq(A,bvec,rcond=None)[0]; G=np.array([[g[0],g[1]],[g[1],g[2]]])
T=np.real(sqrtm(G)); print('T',T.round(4))
Lc={k:np.c_[L[k][:,:2]@T.T,L[k][:,2]] for k in ks}
F2=fams(Lc); print('corrected family lengths',np.linalg.norm(F2,axis=1).round(3),'angles between families',[round(float(np.degrees(np.arccos(abs(F2[i]@F2[j])/np.linalg.norm(F2[i])/np.linalg.norm(F2[j])))),1) for i,j in [(0,1),(1,2),(0,2)]])
np.save('coords_corrected.npy',np.array(Lc,dtype=object),allow_pickle=True)
cc_px=float(np.linalg.norm(F2,axis=1).mean()); json.dump(dict(scale_nm_per_px=0.142/cc_px,cc_px=cc_px),open('scale.json','w')); json.dump(dict(T=T.tolist(),raw_family_px=l.tolist()),open('distortion.json','w'))
print('scale %.5f nm/px, FOV %.2f nm'%(0.142/cc_px,512*0.142/cc_px))
