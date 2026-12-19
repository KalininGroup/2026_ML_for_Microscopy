import json,numpy as np
from scipy import ndimage as ndi
hp=lambda a,s1=1,s2=25: ndi.gaussian_filter(a,s1)-ndi.gaussian_filter(a,s2)
def load(f):
    d=np.load(f); X=d['X'].astype(np.float64); y=d['y'].astype(np.float64); S=d['sfs_um']*1000.0; return X,y,S
def feats(X,S):
    NW,NE,SW,SE_=X[0],X[1],X[2],X[3]; Ssum=NW+NE+SW+SE_
    return [hp(S),hp((NE+SE_-NW-SW)/Ssum,2,25),hp((NW+NE-SW-SE_)/Ssum,2,25),ndi.gaussian_filter(hp(S),3)]
def score(p,y,m):
    a=hp(p)[m]; b=hp(y)[m]; k=np.dot(a,b)/np.dot(a,a); return dict(r=round(float(np.corrcoef(a,b)[0,1]),3),gain=round(float(k),3),rms_nm=round(float(np.sqrt(np.mean((k*a-b)**2))),1),target_rms_nm=round(float(b.std()),1))
Xf,yf,Sf=load('dl_polymer_height.npz'); Xb,yb,Sb=load('dl_polymer_broad.npz')
mf=ndi.binary_erosion(np.ones_like(yf,bool),iterations=25); mb=ndi.binary_erosion(np.load('dl_polymer_broad.npz')['valid'].astype(bool),iterations=25)
Ff=feats(Xf,Sf); Fb=feats(Xb,Sb)
# linear: train on all of fine, apply to broad. Fine and broad have different BSD gain -> normalise each feature by its own image std (scale-free)
nz=lambda F,m:[f/f[m].std() for f in F]
A=np.stack([f[mf] for f in nz(Ff,mf)],1); c=np.linalg.lstsq(A,hp(yf)[mf],rcond=None)[0]
lin_b=sum(ci*f for ci,f in zip(c,nz(Fb,mb)))
out={'vendor_sfs_fine_whole':score(Sf,yf,mf),'vendor_sfs_broad':score(Sb,yb,mb),'linear_fine_to_broad':score(lin_b,yb,mb)}
# for reference: linear trained on broad itself (upper bound for a linear model)
A2=np.stack([f[mb] for f in nz(Fb,mb)],1); c2=np.linalg.lstsq(A2,hp(yb)[mb],rcond=None)[0]; out['linear_trained_on_broad_itself (upper bound)']=score(sum(ci*f for ci,f in zip(c2,nz(Fb,mb))),yb,mb)
# relief size: broad vs fine
out['afm_bandpassed_rms_nm']=dict(fine=round(float(hp(yf)[mf].std()),1),broad=round(float(hp(yb)[mb].std()),1))
# distribution shift of the SEM inputs: robust z of broad inputs under fine statistics
def rz(a,ref): med=np.median(ref); s=1.4826*np.median(np.abs(ref-med)); return (a-med)/s
Sfs=Xf[:4].sum(0); Sbs=Xb[:4].sum(0)
out['bsd_sum_in_fine_range_pct']=round(float((np.abs(rz(Sbs/np.median(Sbs),Sfs/np.median(Sfs)))<4).mean()*100),1)
json.dump(out,open('broad_eval.json','w'),indent=1); print(json.dumps(out,indent=1))
