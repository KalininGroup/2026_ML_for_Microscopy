"""Forward model of the microscope: render a HAADF image of the relaxed model, find atoms the usual way, and see how much the
image itself shifts the measured Si-C and C-C distances (bright Si + probe tails)."""
import numpy as np, json
from scipy import ndimage as ndi
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from ase.io import read
img=np.load('3DStack13-1-exp.npy')[...,0]; L=np.load('3DStack13-1-coord.npy',allow_pickle=True)[()]; ks=sorted(L)
# 1) probe profile from the data: radial average around isolated-ish C atoms (frame 0..4)
W=10; prof=[]
for fi in range(5):
    f=img[fi]; A=L[ks[fi]]; A=A[A[:,2]==0]
    for r,c,_ in A[::3]:
        r0,c0=int(round(r)),int(round(c))
        if W<=r0<512-W and W<=c0<512-W:
            y,x=np.mgrid[-W:W+1,-W:W+1]; rr=np.hypot(y-(r-r0),x-(c-c0)); prof.append((rr.ravel(),f[r0-W:r0+W+1,c0-W:c0+W+1].ravel()))
R=np.concatenate([p[0] for p in prof]); V=np.concatenate([p[1] for p in prof]); b=np.arange(0,W,0.5); rad=np.array([V[(R>=x)&(R<x+0.5)].mean() for x in b])
def model(r,A,s,B,g,C): return A*np.exp(-r**2/(2*s**2))+B/(1+(r/g)**2)+C
mk=b<6.5; p,_=curve_fit(model,b[mk]+0.25,rad[mk],p0=[0.04,2,0.01,3,0.005],bounds=([0,0.5,0,0.5,0],[1,6,1,20,1]),maxfev=20000); print('probe fit: gaussian sigma %.2f px, lorentz gamma %.2f px, tail/core %.2f'%(p[1],p[3],p[2]/p[0]))
# 2) render model structures at the data pixel size (px in Angstrom)
S=json.load(open('scale.json')); px=S['scale_nm_per_px']*10
def render(at, si_ratio=6.5):
    at=at.repeat((3,3,1)); pos=at.positions[:,:2]/px; pos=pos-pos.min(0)+20; Z=np.array([si_ratio if s=='Si' else 1.0 for s in at.get_chemical_symbols()])
    H=int(np.ceil(pos[:,1].max()))+40; Wd=int(np.ceil(pos[:,0].max()))+40; im=np.zeros((H,Wd)); 
    y,x=np.mgrid[-15:16,-15:16]
    for (cx,cy),z in zip(pos,Z):
        ix,iy=int(round(cx)),int(round(cy)); dx,dy=cx-ix,cy-iy; rr=np.hypot(x-dx,y-dy)
        im[iy-15:iy+16,ix-15:ix+16]+=z*(p[0]*np.exp(-rr**2/(2*p[1]**2))+p[2]/(1+(rr/p[3])**2))
    return im,pos,np.array(at.get_chemical_symbols()),at
def detect(im,noise=0.0,rng=None):
    if noise>0: im=im+rng.normal(0,noise,im.shape)
    sm=ndi.gaussian_filter(im,1.0); mx=(sm==ndi.maximum_filter(sm,size=5))&(sm>0.3*np.percentile(sm,99))
    pk=np.argwhere(mx); out=[]
    for r,c in pk:
        if 3<=r<im.shape[0]-3 and 3<=c<im.shape[1]-3:
            w=sm[r-2:r+3,c-2:c+3]; w=w-w.min(); yy,xx=np.mgrid[-2:3,-2:3]; out.append((r+(w*yy).sum()/w.sum(),c+(w*xx).sum()/w.sum()))
    return np.array(out)
res={}
for name,f in [('xTB','g22_xtb_3-fold.xyz'),('Tersoff89','g22_Tersoff_3-fold.xyz'),('ErhartAlbe','g22_Erhart-Albe_3-fold.xyz')]:
    at=read(f); im,pos,sym,atr=render(at)
    true=pos[:,::-1]  # (row,col)
    rng=np.random.default_rng(0); det=detect(im,0.0,rng)
    d,j=cKDTree(det).query(true); ok=d<2
    si=np.nonzero(sym=='Si')[0]; ci=np.nonzero(sym=='C')[0]
    # pick central-tile Si
    cen=true.mean(0); s0=si[np.argmin(np.linalg.norm(true[si]-cen,axis=1))]
    tC=cKDTree(true[ci]); dd,nb=tC.query(true[s0],k=3); nb=ci[nb]
    def ratios(P):
        sic=np.mean(np.linalg.norm(P[nb]-P[s0],axis=1))
        far=[k for k in ci if 6*9<np.linalg.norm(true[k]-true[s0])<10*9]
        tf=cKDTree(true[far]); pr=tf.query_pairs(1.3*np.median(dd)/1.1,output_type='ndarray')
        cc=np.median(np.linalg.norm(P[np.array(far)[pr[:,0]]]-P[np.array(far)[pr[:,1]]],axis=1)); return sic/cc
    Pd=true.copy(); Pd[ok]=det[j[ok]]
    res[name]=dict(true_ratio=round(float(ratios(true)),4),measured_from_image=round(float(ratios(Pd)),4))
    res[name]['image_bias_pct']=round((res[name]['measured_from_image']/res[name]['true_ratio']-1)*100,2)
print(json.dumps(res,indent=1)); json.dump(dict(probe=p.tolist(),results=res),open('imaging_bias.json','w'),indent=1)
