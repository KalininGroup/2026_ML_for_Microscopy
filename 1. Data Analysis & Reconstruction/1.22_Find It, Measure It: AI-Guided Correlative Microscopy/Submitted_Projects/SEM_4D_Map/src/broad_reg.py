import glob,json,numpy as np,tifffile,cv2
from scipy import ndimage as ndi
B=glob.glob("datasets/**/data/Polymer/broad_area/SEM_BSD_AFM/",recursive=True)[0]
t=lambda f: np.nan_to_num(tifffile.imread(B+f).astype(np.float32))
S=sum(t(f'bsd_{q}_broad.tif') for q in ['nw','ne','sw','se']); se=t('sem_se_broad.tif'); sfs=t('bsd_height_broad.tif')
afm=t('afm_topography_trace.tif'); stiff=np.log(t('fire_stiffness_trace.tif')+1); adh=t('fire_adhesion_trace.tif')
PXs=34.0594/1000; PXa=21.9888/500
def lev(a):
    y,x=np.mgrid[:a.shape[0],:a.shape[1]]; A=np.c_[x.ravel(),y.ravel(),np.ones(a.size)]; c=np.linalg.lstsq(A,a.ravel(),rcond=None)[0]; a=a-(A@c).reshape(a.shape)
    return a-np.median(a,axis=1,keepdims=True)
norm=lambda a:((a-a.mean())/a.std()).astype(np.float32)
hp=lambda a,s: a-ndi.gaussian_filter(a,s)
res={}
for name,src,ref in [('afm~vendorSfS',lev(afm),sfs),('afm~SE',lev(afm),se),('stiff~BSD',stiff,S),('adh~BSD',adh,S),('afm~BSD',lev(afm),S)]:
    best=(-9,)
    for sc in [0.96,1.0,1.04]:
        n=int(round(500*PXa/PXs*sc))
        T=cv2.resize(src,(n,n),interpolation=cv2.INTER_AREA)
        for sign in [1,-1]:
            for s in [15,60]:
                m=cv2.matchTemplate(norm(hp(ref,s)),norm(sign*hp(T,s)),cv2.TM_CCOEFF_NORMED); _,c,_,loc=cv2.minMaxLoc(m)
                if c>best[0]: best=(round(c,3),sc,sign,s,loc,n)
    res[name]=best; print(name,best,'offset um',round(best[4][0]*PXs,2),round(best[4][1]*PXs,2))
mask=t('broad_area_afm_nominal_overlap_mask.tif'); yy,xx=np.nonzero(mask); print('nominal UL px',xx.min(),yy.min(),'um',round(xx.min()*PXs,2),round(yy.min()*PXs,2),'size px',xx.max()-xx.min()+1)
# refine around (354,244) with fine detail
n=646; T=cv2.resize(lev(afm),(n,n),interpolation=cv2.INTER_AREA)
for name,ref,sign in [('vendorSfS',sfs,1),('BSD',S,-1)]:
    for s in [5,15]:
        R=norm(hp(ref,s)); Tt=norm(sign*hp(T,s)); y0,x0=244,354; pad=25
        sub=R[y0-pad:y0+n+pad,x0-pad:x0+n+pad]; m=cv2.matchTemplate(sub,Tt,cv2.TM_CCOEFF_NORMED); _,c,_,loc=cv2.minMaxLoc(m)
        print('refine',name,s,round(c,3),'UL',x0-pad+loc[0],y0-pad+loc[1])
