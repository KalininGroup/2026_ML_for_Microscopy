"""Polymer broad area (a second, unseen location ~180 um away): register AFM/FIRE to SEM, clean AFM,
resample to the fine-area pixel size (0.04 um) -> dl_polymer_broad.npz with the same channels as dl_polymer_height.npz."""
import glob,json,numpy as np,tifffile,cv2
from scipy import ndimage as ndi
exec(open('step9_afm_clean.py').read().split('L={k:level_rows')[0].split('P=glob.glob')[0])   # imports only
src=open('step9_afm_clean.py').read()
for fn in ['plane','level_rows','despike']: exec(src[src.index(f'def {fn}'):].split('\ndef ')[0])
B=glob.glob("datasets/**/data/Polymer/broad_area/SEM_BSD_AFM/",recursive=True)[0]
t=lambda f: np.nan_to_num(tifffile.imread(B+f).astype(np.float64))
PXs=34.0594/1000; PXa=21.9888/500; UL=(357,243); n=646           # registration: AFM UL in SEM px (match to vendor SfS, r 0.75)
afm=level_rows(t('afm_topography_trace.tif')); afm,_=despike(afm,8.0); afm=level_rows(afm,1)
stiff=np.log(t('fire_stiffness_trace.tif')); adh=t('fire_adhesion_trace.tif')
up=lambda a: cv2.resize(a.astype(np.float32),(n,n),interpolation=cv2.INTER_LINEAR)
x0,y0=UL; w=min(n,1000-x0); h=min(n,1000-y0)
crop=lambda a: a[y0:y0+h,x0:x0+w]
chs=[t('bsd_nw_broad.tif'),t('bsd_ne_broad.tif'),t('bsd_sw_broad.tif'),t('bsd_se_broad.tif'),t('sem_se_broad.tif')]
Xs=np.stack([crop(c) for c in chs]); sfs=crop(t('bsd_height_broad.tif')); Y=up(afm)[:h,:w]*1000; ST=up(stiff)[:h,:w]; AD=up(adh)[:h,:w]
f=PXs/0.04; W2,H2=int(round(w*f)),int(round(h*f))
rs=lambda a: cv2.resize(a.astype(np.float32),(W2,H2),interpolation=cv2.INTER_AREA)
X=np.stack([rs(c) for c in Xs]); y=rs(Y); sf=rs(sfs); st=rs(ST); ad=rs(AD)
np.savez_compressed('dl_polymer_broad.npz',X=X,y=y,valid=np.ones_like(y,np.uint8),channels=np.array(['BSD_NW','BSD_NE','BSD_SW','BSD_SE','SE']),px_um=np.float32(0.04),sfs_um=sf,
    fire_log_stiffness=st,fire_adhesion=ad)
# full broad SEM field at 0.04 um (for maps outside AFM)
np.savez_compressed('poly_broad_full.npz',X=np.stack([cv2.resize(c.astype(np.float32),(int(1000*f),int(1000*f)),interpolation=cv2.INTER_AREA) for c in chs]),
    sfs_um=cv2.resize(t('bsd_height_broad.tif').astype(np.float32),(int(1000*f),int(1000*f)),interpolation=cv2.INTER_AREA),afm_ul_px=np.array([x0*f,y0*f]),afm_size_px=np.array([W2,H2]))
print('broad test set',X.shape,'y range nm',np.percentile(y,[1,99]).round(1),'field um',round(W2*0.04,1),round(H2*0.04,1))
# fine registration: shift AFM/FIRE by (dy,dx)=(-4,+5) px (0.04 um px), chosen by BSD quadrant slopes vs AFM gradients (physical, independent of the vendor height)
d=dict(np.load('dl_polymer_broad.npz'))
dy,dx=-4,5; sh=lambda a: np.roll(np.roll(a,dy,0),dx,1)
for k in ['y','fire_log_stiffness','fire_adhesion']: d[k]=sh(d[k])
v=np.ones_like(d['y'],np.uint8); v[dy:,:]=0 if dy<0 else 0; v[:, :dx]=0
d['valid']=v; np.savez_compressed('dl_polymer_broad.npz',**d); print('fine shift applied',dy,dx,'valid frac',v.mean())
